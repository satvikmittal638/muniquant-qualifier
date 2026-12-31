"""Which order timing failures matter? Paired cost and latency shocks."""

import numpy as np
import pandas as pd

from ..extensions.paths import inputs
from .monte import HOURS, build, draw, metric, plans
from .prelaunch import OUT


def main():
    x = inputs()
    feed = build(x)
    rng = np.random.default_rng(7004)
    results = []
    for _ in range(20):
        idx = draw(rng, 100, 10)
        o, c, q = plans(x, feed, idx, idx, len(x.b))
        noise = rng.random(idx.shape)
        hour = np.arange(HOURS) % 12
        for tag, p in [
            ("ordinary", 0),
            ("tenth", 0.10),
            ("quarter", 0.25),
            ("half", 0.50),
            ("all", 1.0),
        ]:
            for scope, h in [("opening", 0), ("exit", 1), ("other", -1)]:
                if not p and h != 0:
                    continue
                late = (noise < p) & ((hour == h) if h >= 0 else (hour > 1))
                # Isolate a single delayed target at a time without propagating held signals.
                for name in ["armed", "against_all", "no_fade"]:
                    pos = q[name]
                    shifted = np.where(late, np.pad(pos[:, :-1], ((0, 0), (1, 0))), pos)
                    result = metric(o, c, shifted)
                    results.append(result.assign(name=name, scope=scope, tag=tag))
    a = pd.concat(results, ignore_index=True)
    out = a.groupby(["scope", "tag", "name"]).agg(
        n=("net", "size"),
        median=("sharpe", "median"),
        low=("sharpe", lambda a: a.quantile(0.05)),
        dd95=("dd", lambda a: a.quantile(0.95)),
        loss_pct=("net", lambda a: 100 * (a < 0).mean()),
        min_trades=("trades", "min"),
    )
    print(out.xs("armed", level="name").round(3))
    out.to_csv(OUT / "fills.csv")


if __name__ == "__main__":
    main()
