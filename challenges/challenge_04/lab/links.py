"""Secondary interaction experiments. Entirely exploratory."""

import numpy as np
import pandas as pd

from .search import paths, sr
from .tapes import OUT, books


def links(b, n, f, r):
    def flag(k):
        return f[k].gt(0).astype(int).values

    def net(cat, ws=("pre", "aft")):
        return np.sign(sum((f[cat + "_" + w + "+"] - f[cat + "_" + w + "-"]).values for w in ws))

    def lag(k):
        return np.r_[0, k[:-1]]

    neg, pos = flag("INVE_pre-"), flag("INVE_pre+")
    prev = lag(flag("INVE_int+"))
    j = flag("INVE_aft+")
    energy = net("ENER")
    gt = net("GEOP") * net("TRAD")
    trade = net("TRAD", ["pre"])
    geo = net("GEOP", ["aft"])
    dm = net("PHYS")
    phys = flag("PHYS_aft+") + flag("PHYS_aft-")
    md = lag(net("MACR", ["int"])) * dm
    td = lag(net("TRAD", ["int"])) * net("PHYS", ["pre"])
    input_cost = lag(flag("ENER_int-"))
    pair = neg + pos - 1
    v1 = np.minimum(2 - 2 * prev, 2 * neg - 1 + j - dm)
    veto = np.minimum(2 - 2 * prev, pair + j)
    combo = pair + j - prev
    ix = energy * trade
    gx = energy * geo
    es = ix + gx
    av = f.filter(regex="aft|pre").sum(axis=1).gt(0).values
    cores = {
        "v1": v1,
        "veto": veto,
        "combo": combo,
        "strong": combo + j,
        "pair": pair,
        "blend": pair + v1,
        "tilt": veto + v1,
        "cons": 2 * pair - 1 + j - prev,
    }
    mods = dict(
        GT=gt,
        ET=ix,
        EG=gx,
        MD=md,
        TD=td,
        ES=es,
        all3=gt + es,
        all5=gt + es + md + td,
        policy=gt + trade + geo,
        inverseTrade=gt - flag("TRAD_pre-"),
        demand=gt + phys,
        trade=trade,
        energy=gt + input_cost,
        cost=gt + es + input_cost,
        physical=gt + es + phys,
        tradeDemand=gt - flag("TRAD_pre-") + phys,
        rare=gt + md + td,
    )
    q = {}
    for k, c in dict(**cores, **mods).items():
        q[k] = c
    for k, c in cores.items():
        for label, mod in mods.items():
            for weight in [1, 2]:
                q[f"{k}.{label}.{weight}"] = c + weight * mod
    q["strong.capped"] = cores["strong"] + gt + np.sign(es)
    q["combo.capped"] = combo + gt + np.sign(es)
    return {k: (np.clip(x, -2, 2) * av).repeat(12).astype("int8") for k, x in q.items()}


def tabulate(func):
    data = []
    for name, args in books().items():
        b = args[0]
        q = func(*args)
        df = pd.DataFrame(index=list(q))
        for case, fee, delay in [("base", 2.5, 0), ("late", 2.5, 1), ("stress", 5, 1)]:
            x = paths(b, np.stack(list(q.values())), fee, delay)
            for key, y in [
                ("full", x),
                ("recent", x[:, 6:]),
                ("dev", x[:, 6:8]),
                ("last", x[:, 8:]),
            ]:
                df[case + "_" + key] = sr(y.reshape(len(x), -1))
            df[[case + str(i + 1) for i in range(9)]] = sr(x)
        df.columns = [name[0] + "_" + c for c in df]
        data.append(df)
    both = pd.concat(data, axis=1)
    both.to_csv(OUT / (func.__name__ + ".csv"))
    return both


if __name__ == "__main__":
    tabulate(links)
