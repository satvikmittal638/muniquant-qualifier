"""Exploratory 170-day backtests. The entire dataset has already been inspected."""

import numpy as np
import pandas as pd

from challenges.challenge_04.bot.research import candidates, features
from challenges.challenge_04.research.v2.features_v2 import build_day_features_v2

from .tapes import OUT, books


def plans(b, n, f, r):
    t = features(b, n)
    v = candidates(t)
    a = build_day_features_v2(b.reset_index(), n)
    m, p, j, w = [
        f[k].gt(0).values.astype(int) for k in ["INVE_pre-", "INVE_pre+", "INVE_aft+", "INVE_int+"]
    ]
    w = np.r_[0, w[:-1]]
    s = m + p - 1
    g = t.stock.values
    d = t.demand.values
    avail = t.available.values

    def prev(k):
        return f[k].shift(fill_value=0).gt(0).values.astype(int)

    y = prev("ENER_int-")
    u = prev("SUPP_int-")

    def flag(k):
        return f[k].gt(0).values.astype(int)

    ac = flag("PHYS_aft-") + flag("PHYS_aft+")
    rare = a.v2_geop_trad_agree.values + a.v2_anal_mid_prev.values
    rare3 = rare + a.v2_trad_late_prev_rev.values
    rare4 = rare3 + a.v2_anal_late_prev_rev.values
    core = a.ic_bench.values
    np.testing.assert_array_equal(core, v["inventory_chain"][::12])
    q = {
        "v1": core,
        "negative": g,
        "paired": s,
        "calendar": t.calendar.values,
        "AG2": core + rare,
        "AG3": core + rare3,
        "AG4": core + rare4,
    }
    for k in a:
        if k.startswith("v2_") and a[k].isin([-1, 0, 1]).all():
            q[k] = a[k].values
            q["v1+" + k] = core + a[k].values
    o = pd.Series(b.open.values[::12])
    mods = {
        "none": 0,
        "fadeDemand": -d,
        "fadePre": -t.usage.values,
        "eveningDemand": ac,
        "AG2": rare,
        "AG4": rare4,
        "energy": y,
        "supply": u,
        "input": y + u,
        "shortage": flag("SUPP_pre-") - flag("SUPP_aft-") + 1,
        "supplyRelief": -flag("SUPP_aft-") + 1,
        "trade": -flag("TRAD_pre-"),
        "analyst": -prev("ANAL_int+"),
        "tradeDemand": ac - flag("TRAD_pre-"),
        "supplyEnergy": y + flag("SUPP_pre-"),
        "calendar": t.calendar.values * 2,
    }
    for length in (5, 20, 60, 100, 120):
        mods[f"fade{length}"] = np.sign(-o.diff(length)).fillna(0).values
        mods[f"sma{length}"] = np.sign(o.rolling(length).mean() - o).fillna(0).values
        mods[f"trend{length}"] = -mods[f"fade{length}"]
    for k, h in dict(
        stock=g,
        paired=s,
        blend=s + g,
        tilt=2 * s + g,
        balanced=2 * s - 1,
        conservative=2 * s - m * (1 - p),
        strict=2 * s,
    ).items():
        for label, base in [
            ("plain", h),
            ("plus", h + j),
            ("veto", np.where(w, np.minimum(0, h + j), h + j)),
            ("revision", h + j - w),
            ("strong", h + 2 * j - w),
        ]:
            for name, mod in mods.items():
                q[f"{k}.{label}.{name}"] = base + mod
    # Ridge estimates on expanding samples, updated once per round, with or without calendar controls
    xs = f.clip(upper=1).copy()
    cols = xs.filter(regex="int").columns
    xs[cols] = xs[cols].shift(fill_value=0)
    for label, xx in [
        ("inventory", xs.filter(regex="INVE")),
        ("major", xs.filter(regex="INVE|ENER|SUPP")),
        ("all", xs),
    ]:
        for cal in (0, 1):
            for penalty in [25, 200]:
                pred = np.zeros(len(f))
                X = xx.to_numpy(float)
                if cal:
                    X = np.column_stack([X, t.weekday])
                for i in range(206, len(f), 170):
                    mx = X[:i].mean(0)
                    mat = X[:i] - mx
                    beta = np.linalg.solve(
                        mat.T @ mat + penalty * np.eye(mat.shape[1]), mat.T @ r.values[:i]
                    )
                    pred[i : i + 170] = (X[i : i + 170] - mx) @ beta
                q[f"ridge.{label}.{cal}.{penalty}"] = np.rint(pred / 10)
    out = {}
    for k, daily in q.items():
        z = (np.clip(daily, -2, 2) * avail).astype("int8").repeat(12)
        out[k] = z
        if k in ["negative", "v1", "paired", "AG2", "AG4"] or (
            "." in k and k.split(".")[-1] in ["none", "energy", "eveningDemand", "AG2", "fade100"]
        ):
            for i in [1, 2, 3]:
                flat = z.copy().reshape(-1, 12)
                flat[:, :i] = 0
                out[k + f".wait{i}"] = flat.ravel()
                out[k + f".carry{i}"] = np.r_[np.zeros(i, dtype="int8"), z[:-i]]
    return out


def paths(b, q, fee=2.5, delay=0):
    z = np.atleast_2d(q)[:, 432:].reshape(-1, 9, 2040).copy()
    z[:, :, 0] = 0
    if delay:
        z[:, :, delay:] = z[:, :, :-delay].copy()
        z[:, :, :delay] = 0
    op = b.open.values[432:].reshape(9, 2040)
    cl = b.close.values[432:].reshape(9, 2040)
    gross = (cl - op) * z * 25
    cost = np.abs(np.diff(z, axis=2, prepend=0)) * op * 25 * fee / 1e4
    eq = 1e6 + (gross - cost).cumsum(axis=2)
    return (gross - cost) / (eq - gross + cost)


def sr(x):
    with np.errstate(invalid="ignore"):
        return np.sqrt(3024) * x.mean(axis=-1) / x.std(axis=-1, ddof=1)


def screen():
    tables = []
    for name, (b, n, f, r) in books().items():
        ps = plans(b, n, f, r)
        frames = []
        for i in range(0, len(ps), 48):
            keys = list(ps)[i : i + 48]
            mat = np.stack([ps[k] for k in keys])
            df = pd.DataFrame(index=keys)
            for c, fee, delay in [("base", 2.5, 0), ("late", 2.5, 1), ("stress", 5, 1)]:
                x = paths(b, mat, fee, delay)
                for tag, y in [
                    ("all", x),
                    ("early", x[:, :6]),
                    ("recent", x[:, 6:]),
                    ("dev2", x[:, 6:8]),
                    ("last", x[:, 8:]),
                ]:
                    df[c + "_" + tag] = sr(y.reshape(len(keys), -1))
                df[[c + str(i + 1) for i in range(9)]] = sr(x)
            frames.append(df)
        table = pd.concat(frames)
        table.to_csv(OUT / (name.split()[0] + "_search.csv"))
        tables.append(table)
    print(len(table))


if __name__ == "__main__":
    screen()
