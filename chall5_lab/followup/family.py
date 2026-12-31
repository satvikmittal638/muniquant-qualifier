"""Paired block confidence bands for fixed variants relative to the deployed baseline."""

import numpy as np
import pandas as pd

from ..extensions.paths import fast, inputs
from ..extensions.search import STARTS, context
from .confirm import sr
from .manage import features, variant_paths
from .prelaunch import OUT


def main():
    x = inputs()
    ctx = context(x)
    f = features(x)
    rng = np.random.default_rng(5802)
    series = []
    for d in STARTS:
        paths = variant_paths(x, ctx, f, d)
        series.append(np.stack([fast(x, d * 12, q)[0] for q in paths.values()]))
    r = np.stack(series, axis=1)
    assert list(paths)[0] == "armed"
    total = r.shape[1] * r.shape[2]
    observed = sr(r.reshape(len(paths), -1))
    diff = observed - observed[0]
    ix = list(paths).index("against_all")
    rows = []
    for day in [5, 10, 17, 34]:
        n = 170 // day
        z = r.reshape(len(paths), 3 * n, day * 12)
        w = rng.multinomial(n, np.ones(n) / n, size=(10000, 3)).reshape(-1, 3 * n)
        sums = w @ z.sum(-1).T
        sq = w @ (z * z).sum(-1).T
        boot = np.sqrt(3024) * sums / total / np.sqrt((sq - sums * sums / total) / (total - 1))
        delta = boot - boot[:, 0:1]
        se = delta.std(axis=0, ddof=1)
        active = se > 1e-9
        max_z = ((delta[:, active] - diff[active]) / se[active]).max(1)
        zscore = diff[ix] / se[ix]
        rows.append(
            dict(
                days=day,
                paths=len(paths),
                active=int(active.sum()),
                difference=diff[ix],
                se=se[ix],
                max_t_tail=(1 + (max_z >= zscore).sum()) / 10001,
                lower_simultaneous=diff[ix] - np.quantile(max_z, 0.95) * se[ix],
            )
        )
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    df.to_csv(OUT / "family.csv", index=False)


if __name__ == "__main__":
    main()
