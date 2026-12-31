"""Path-dependent alternatives, each modified one component at a time."""

import numpy as np
import pandas as pd

from ..extensions.paths import fast, inputs, metrics, pulse
from ..extensions.priority import NAME
from ..extensions.search import STARTS, candidates, combine, context
from .prelaunch import OUT


def features(x):
    price = pd.Series(x.price)
    r = 1e4 * np.log(price / price.shift(1))
    frame = pd.DataFrame(index=price.index)
    for lag in [3, 12, 24, 60, 120]:
        frame[f"r{lag}"] = r.rolling(lag).sum()
        frame[f"vol{lag}"] = np.sqrt((r * r).rolling(lag).mean())
    frame["trend"] = frame.r60.abs() / r.abs().rolling(60).sum()
    frame["hour"] = x.b.index.hour
    frame["reversal"] = pulse(x)
    # Text-level evidence over the last 60 eligible bars. A new item can enter this statistic now.
    z = x.n.copy()
    z["sgn"] = z.strength * np.where(z.sentiment == "positive", 1, -1)
    h = (
        z.groupby(["tradable_from_bar", z.category.str[:4]])
        .sgn.sum()
        .unstack(fill_value=0)
        .reindex(x.b.index, fill_value=0)
    )
    for label, v in [
        ("demand", h.PHYS + h.TRAD + h.MACR),
        ("supply", h.SUPP + h.ENER - h.PROD),
        ("all", h.sum(1)),
        ("inventory", h.INVE),
    ]:
        # Each 60-hour interval spans five complete trading days across all clock phases.
        u = v.rolling(60).sum()
        frame[label] = (u - u.rolling(1200).mean().shift(1)).to_numpy()
    frame["mh"] = pd.Series(np.repeat(x.mh, 12)).rolling(60).mean()
    frame["mark"] = np.repeat(x.mh, 12)
    return frame


def variant_paths(x, ctx, frame, d):
    s = d * 12
    part = candidates(ctx, s, s + 2040)
    f = frame.iloc[s : s + 2040].reset_index(drop=True)
    pos = part["fade"]
    bg = part["quiet50"]
    inv = part["inventory"]
    q0 = part[NAME]
    paths = {"armed": q0}
    ref = x.price[s : s + 2040]
    raw = {}
    for name in [
        "wait_1",
        "wait_3",
        "wait_6",
        "wait_12",
        "wait_24",
        "expire_24",
        "expire_36",
        "expire_48",
        "only_24_48",
        "only_12_48",
        "confirmed",
        "new_day",
        "recovered_half",
        "previous_min",
        "end_trend",
    ]:
        raw[name] = np.zeros_like(pos)
    for stop in [100, 200, 300, 400]:
        raw[f"stop_{stop}"] = np.zeros_like(pos)
        raw[f"bank_{stop}"] = np.zeros_like(pos)
        raw[f"trail_{stop}"] = np.zeros_like(pos)
    for threshold in [40, 50, 60]:
        raw[f"calm_{threshold}"] = np.zeros_like(pos)
        raw[f"volatile_{threshold}"] = np.zeros_like(pos)
    for v in ["r3", "r12", "r24", "demand", "supply", "inventory", "all", "mh", "mark"]:
        for cond in ["with", "against"]:
            raw[f"{cond}_{v}"] = np.zeros_like(pos)
    available = 1
    for i in np.flatnonzero(pos):
        if i < available:
            continue
        available = i + 60
        sel = slice(i, available)
        side = pos[i]
        assert (pos[sel] == side).all()
        r = (ref[sel] / ref[i] - 1) * 1e4 * side
        age = np.arange(len(r))

        def put(name, active, sel=sel, side=side):
            raw[name][sel] = side * active

        for wait in [1, 3, 6, 12, 24]:
            put(f"wait_{wait}", age >= wait)
        for cut in [24, 36, 48]:
            put(f"expire_{cut}", age < cut)
        for k in (12, 24):
            put(f"only_{k}_48", (age >= k) & (age < 48))
        put("confirmed", np.maximum.accumulate(r) > 30)
        put("new_day", age >= 20 - f.hour.iat[i])
        put("recovered_half", np.maximum.accumulate(r) < abs(f.r60.iat[i]) * 0.5)
        put("previous_min", np.maximum.accumulate(r - np.minimum.accumulate(r)) > 50)
        put("end_trend", np.maximum.accumulate(side * f.r12.values[sel]) > 0)
        for threshold in [100, 200, 300, 400]:
            put(f"stop_{threshold}", np.minimum.accumulate(r) > -threshold)
            put(f"bank_{threshold}", np.maximum.accumulate(r) < threshold)
            put(
                f"trail_{threshold}",
                np.minimum.accumulate(r - np.maximum.accumulate(r)) > -threshold,
            )
        for threshold in (40, 50, 60):
            put(f"calm_{threshold}", int(f.vol60.iat[i] <= threshold))
            put(f"volatile_{threshold}", int(f.vol60.iat[i] > threshold))
        for v in ["r3", "r12", "r24", "demand", "supply", "inventory", "all", "mh", "mark"]:
            put(f"with_{v}", int(side * f[v].iat[i] >= 0))
            put(f"against_{v}", int(side * f[v].iat[i] <= 0))
    for tag, r in raw.items():
        paths[tag] = combine(inv, np.where(r != 0, r, bg))
    for size in [1, 2, 3, 4]:
        paths[f"inventory_size_{size}"] = combine(inv, np.where(pos != 0, pos, bg), size)
    for trigger in [0.8, 0.9, 0.95, 1.0, 1.05, 1.1]:
        v = x.w.INVE.iloc[d : d + 170].values - 400
        z = np.zeros_like(inv)
        z[::12] = np.sign(v) * (abs(v) >= round(trigger * 1000))
        z[0] = 0
        paths[f"inventory_cut_{trigger}"] = combine(z, np.where(pos != 0, pos, bg))
    for key in ("r3", "r12", "r24", "r60", "demand", "supply", "inventory", "all", "mh"):
        for sign, name in [(1, "with"), (-1, "against")]:
            keep = inv * f[key].values * sign >= 0
            paths["inventory_" + name + "_" + key] = combine(
                inv, np.where(pos != 0, pos, bg), np.where(keep, 4, 2)
            )
    for floor in [35, 40, 45, 50]:
        sz = np.clip(np.rint(4 * floor / f.vol60.to_numpy()), 1, 4).astype(int)
        paths["dynamic_inv_" + str(floor)] = combine(inv, np.where(pos != 0, pos, bg), sz)
    return paths


def main():
    x = inputs()
    ctx = context(x)
    f = features(x)
    rows = []
    for d in STARTS:
        test = variant_paths(x, ctx, f, d)
        for k, q in test.items():
            for cost, lag in [(2.5, 0), (5.0, 0), (2.5, 1)]:
                base = metrics(*fast(x, d * 12, test["armed"], cost, lag))
                r = fast(x, d * 12, q, cost, lag)
                m = metrics(*r)
                daily = (
                    (r[2] - fast(x, d * 12, test["armed"], cost, lag)[2]).reshape(170, 12).sum(1)
                )
                rows.append(
                    dict(
                        name=k,
                        start=d,
                        fee=cost,
                        delay=lag,
                        diff=m["sharpe"] - base["sharpe"],
                        net_gain=daily.sum(),
                        increment_without_best_day=daily.sum() - daily.max(),
                        affected_days=(abs(daily) > 0.01).sum(),
                        **m,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "manage.csv", index=False)
    base = df[(df.delay == 0) & (df.fee == 2.5)]
    g = base.groupby("name").agg(
        worst=("diff", "min"),
        average=("diff", "mean"),
        min_days=("affected_days", "min"),
        worst_net=("net_gain", "min"),
        worst_trimmed=("increment_without_best_day", "min"),
    )
    g["worst_double"] = df[df.fee == 5].groupby("name")["diff"].min()
    g["worst_delay"] = df[df.delay == 1].groupby("name")["diff"].min()
    print(len(g), "variants")
    print(g.sort_values(["worst", "average"], ascending=False).head(12).round(3).to_string())
    print(g.sort_values("average", ascending=False).head(8).round(3).to_string())
    g.to_csv(OUT / "manage_summary.csv")


if __name__ == "__main__":
    main()
