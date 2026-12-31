"""Repeat the news-only screen under shuffled inventory labels, retaining chronological cutoffs."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .forecast import features, labels
from .search import paths, sr
from .tapes import OUT, books


def run(args, rng, repetitions):
    b, n, f, _ = args
    y = labels(f)[["both", "neither"]].values
    # Use common permutation indices across hours and across the two mutually exclusive outcomes.
    ids = np.broadcast_to(np.arange(len(y)), (repetitions + 1, len(y))).copy()
    for lo, hi in zip([51, *range(376, 1396, 170)], range(376, 1566, 170), strict=True):
        ids[1:, lo:hi] = rng.permuted(ids[1:, lo:hi], axis=1)
    scores = []
    for h in [14, 17, 19]:
        x = features(b, n, f, h)["news"]
        delta = np.zeros((len(ids), len(x)))
        for i in range(376, len(x), 170):
            scaler = StandardScaler().fit(x[51:i])
            tr = scaler.transform(x[51:i])
            test = scaler.transform(x[i : i + 170])
            for j, m in enumerate(ids):
                yy = y[m[51:i]]
                for k, sign in enumerate([1, -1]):
                    model = LogisticRegression(C=0.001, max_iter=500).fit(tr, yy[:, k])
                    delta[j, i : i + 170] += sign * (
                        model.predict_proba(test)[:, 1] - yy[:, k].mean()
                    )
        for cut in [0, 0.1]:
            z = np.roll(np.sign(delta) * (np.abs(delta) > cut), -1, axis=1)
            z[:, -1] = 0
            z[:, 35::170] = 0
            plan = np.zeros((*z.shape, 12), dtype="int8")
            plan[:, :, h - 8 :] = z[:, :, None]
            profit = paths(b, plan.reshape(len(z), -1))[:, 2:]
            scores.append(sr(profit.reshape(len(z), -1)))
    return np.stack(scores, axis=1)


def main():
    rng = np.random.default_rng(9002)
    a, c = [run(args, rng, 199) for args in books().values()]
    out = {}
    for name, z in [("practice", a), ("challenge", c), ("min", np.minimum(a, c))]:
        out[name + "_14"] = z[:, 1]
        out[name + "_max"] = np.nanmax(z, axis=1)
        print(name, z[0, 1], (1 + sum(out[name + "_max"][1:] >= z[0, 1])) / len(z))
    pd.DataFrame(out).to_csv(OUT / "placebo.csv", index=False)


if __name__ == "__main__":
    main()
