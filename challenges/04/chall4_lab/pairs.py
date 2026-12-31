"""Joint product screen with a weekly circular-shift placebo for the maximum."""

from itertools import combinations, product

import numpy as np
import pandas as pd

from .tapes import OUT, books


def design(f):
    keys = sorted(set(k[:4] for k in f))
    terms = {}
    for cat in keys:
        xs = {w: f[cat + "_" + w + "+"] - f[cat + "_" + w + "-"] for w in ("pre", "aft", "int")}
        terms[cat] = [
            np.sign(x).values
            for x in (xs["pre"] + xs["aft"], xs["pre"], xs["aft"], xs["int"].shift(fill_value=0))
        ]
    labels = ["open", "pre", "aft", "prior"]
    return pd.DataFrame(
        {
            f"{a}.{labels[i]}*{b}.{labels[j]}": terms[a][i] * terms[b][j]
            for a, b in combinations(keys, 2)
            for i, j in product(range(4), repeat=2)
        },
        index=f.index,
    )


def centered(x):
    x = x - x.mean(axis=0)
    return x / np.sqrt(np.sum(x * x, axis=0))


def explore():
    rng = np.random.default_rng(825)
    stats = {}
    for key, (_b, _n, f, r) in books().items():
        y = r.copy()
        for i, k in [(3, "SUPP_aft+"), (4, "ENER_pre+")]:
            z = (f.index.dayofweek == i) & (f.index.year < 2025)
            y[z] -= y[z].groupby(f[k].gt(0)[z]).transform("mean")
        signals = design(f)
        for era, ix in [("old", slice(36, -510)), ("recent", slice(-510, None))]:
            x = centered(signals.iloc[ix].values)
            a = centered(y.iloc[ix].values)
            stats[key[0], era] = np.stack([np.roll(a, k) for k in range(0, len(a), 5)]) @ x
    table = pd.DataFrame({k + era: t[0] for (k, era), t in stats.items()}, index=signals.columns)
    for era in ["old", "recent", "both"]:
        parts = [t for (k, label), t in stats.items() if era in ("both", label)]
        obs = np.mean([t[0] for t in parts], axis=0)
        maxima = []
        for _ in range(50):
            random = np.mean([t[rng.integers(0, len(t), 200)] for t in parts], axis=0)
            maxima.extend(np.abs(random).max(axis=1))
        table[era] = obs
        table[era + "_adj"] = [(1 + np.sum(maxima >= abs(t))) / (1 + len(maxima)) for t in obs]
    table.to_csv(OUT / "pairs.csv")
    print(table.loc[table.both.abs().nlargest(6).index].round(4).to_string())


if __name__ == "__main__":
    explore()
