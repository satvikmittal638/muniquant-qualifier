"""Which news actually matters for filtering C5 price reversals?"""

import numpy as np
import pandas as pd

from ..extensions.paths import fast, inputs
from ..extensions.search import STARTS, candidates, context
from .confirm import events, sr
from .prelaunch import OUT


def main():
    x = inputs()
    ctx = context(x)
    n = x.n
    sign = np.where(n.sentiment == "positive", 1, -1)
    weight = (1000 * n.strength).round().astype(int) * sign

    def signal(amount):
        v = (
            amount.groupby(n.tradable_from_bar)
            .sum()
            .reindex(x.b.index, fill_value=0)
            .rolling(60)
            .sum()
        )
        return (v * 1200 - v.shift(1).rolling(1200).sum()).to_numpy()

    tests = {"all": signal(weight), "count": signal(pd.Series(sign, index=n.index))}
    for col in ["window", "category"]:
        for val in sorted(n[col].unique()):
            tests["only_" + val] = signal(weight.where(n[col] == val, 0))
            tests["drop_" + val] = signal(weight.where(n[col] != val, 0))
    for level in [0.35, 0.5, 0.65]:
        tests["strong_" + str(level)] = signal(weight.where(n.strength >= level, 0))
    for lag in [1, 3, 6, 12, 24, 36, 48, 60, 120, 240]:
        tests[f"lag_{lag}"] = np.roll(tests["all"], lag)
    stats = []
    for d in STARTS:
        s = d * 12
        p = candidates(ctx, s, s + 2040)
        idx, plan = events(p)
        side = p["fade"][idx]
        k = idx + s
        ref = side * tests["all"][k] <= 0
        for name in ["keep_every", "skip_every", *tests]:
            if name in tests:
                keep = side * tests[name][k] <= 0
            else:
                keep = np.full(len(k), name == "keep_every")
            q = plan(keep)[0]
            r, _, pnl, _ = fast(x, s, q)
            stats.append(
                dict(
                    start=d,
                    name=name,
                    kept=keep.sum(),
                    changed=(keep != ref).sum(),
                    net=pnl.sum(),
                    sr=sr(r),
                    late=sr(fast(x, s, q, delay=1)[0]),
                )
            )
    df = pd.DataFrame(stats)
    wide = df.pivot(index="name", columns="start", values="sr")
    g = df.groupby("name").agg(
        net=("net", "sum"),
        kept=("kept", "sum"),
        changed=("changed", "sum"),
        late_min=("late", "min"),
    )
    g["min_delta"] = (wide - wide.loc["keep_every"]).min(axis=1)
    out = g.join(wide)
    out.to_csv(OUT / "origins.csv")
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
