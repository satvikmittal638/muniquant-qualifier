"""Sensitivity to artificial joins in a block simulation of the C5 market."""

import numpy as np
import pandas as pd

from ..extensions.paths import inputs
from .monte import HOURS, build, metric, plans
from .prelaunch import OUT


def matched(x, h, rng, n, days):
    # Find a new Monday with a similar preceding week. Never use the following
    # week for matching. This is a simulator assumption, not a trading signal.
    mondays = np.arange(1056, len(x.day) - days + 1, 5) * 12
    r = 1e4 * np.log(x.b.close.values / x.price)

    def state(end):
        i = end[:, None] + np.arange(-60, 0)
        return np.stack([r[i].sum(1), np.sqrt(np.mean(r[i] ** 2, 1)), h[i].sum(1)], axis=1)

    ref = state(mondays)
    scales = ref.std(0)
    ends = np.full(n, len(x.b))
    blocks = []
    ties = 0
    for _ in range(0, 170, days):
        diff = (state(ends)[:, None, :] - ref[None, :, :]) / scales
        dist = np.sum(diff**2, axis=2)
        # Disallow the original continuation and the identical block just drawn.
        dist[(mondays == ends[:, None]) | (mondays == ends[:, None] - days * 12)] = np.inf
        nearest = np.argpartition(dist, 9, axis=1)[:, :10]
        start = mondays[nearest[np.arange(n), rng.integers(0, 10, n)]]
        ties += sum(start == ends)
        blocks.append(start[:, None] + np.arange(days * 12))
        ends = start + days * 12
    assert ties == 0
    return np.hstack(blocks)[:, :HOURS]


def main():
    x = inputs()
    feed = build(x)
    rng = np.random.default_rng(6615)
    rows = []
    for d in [5, 10, 20, 170]:
        if d == 170:
            batches = [np.arange(1056, 1397, 5)[:, None] * 12 + np.arange(HOURS)]
        else:
            batches = [matched(x, feed[0], rng, 100, d) for _ in range(20)]
        for px in batches:
            o, c, targets = plans(x, feed, px, px, len(x.b))
            for name in ["armed", "against_all", "no_fade"]:
                rec = metric(o, c, targets[name])
                rec["days"] = d
                rec["name"] = name
                rows.append(rec)
    result = pd.concat(rows, ignore_index=True)
    out = result.groupby(["days", "name"]).agg(
        n=("net", "size"),
        median=("sharpe", "median"),
        low=("sharpe", lambda a: a.quantile(0.05)),
        dd95=("dd", lambda a: a.quantile(0.95)),
        loss_pct=("net", lambda a: 100 * (a < 0).mean()),
        min_trades=("trades", "min"),
    )
    print(out.round(3))
    out.to_csv(OUT / "joins.csv")


if __name__ == "__main__":
    main()
