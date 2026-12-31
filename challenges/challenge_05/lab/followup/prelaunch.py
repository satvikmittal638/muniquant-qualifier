"""Offline stability diagnostics only. Stay within this market."""

from pathlib import Path

import numpy as np
import pandas as pd

from harness.common import write

from ..extensions.paths import fast, inputs
from ..extensions.priority import NAME
from ..extensions.search import STARTS, candidates, context

OUT = Path(__file__).parent / "results"


def measure():
    x = inputs()
    ctx = context(x)
    returns = []
    gross = []
    cost = []
    net = []
    for d in STARTS:
        s = d * 12
        plans = candidates(ctx, s, s + 2040)
        records = [fast(x, s, q) for q in plans.values()]
        returns.append(np.stack([rec[0] for rec in records]))
        gross.append(np.stack([rec[2] + rec[3] for rec in records]))
        cost.append(np.stack([rec[3] for rec in records]))
        net.append(np.stack([rec[2] for rec in records]))
    keys = list(plans)
    j = keys.index(NAME)
    r = np.stack(returns)
    checks = []
    for i in range(3):
        train = np.delete(r, i, 0).transpose(1, 0, 2).reshape(len(keys), -1)
        sr = np.sqrt(3024) * train.mean(1) / train.std(1, ddof=1)
        best = sr.argmax()
        test = np.sqrt(3024) * r[i].mean(1) / r[i].std(1, ddof=1)
        checks.append(
            dict(
                test=i + 1,
                train_best=keys[best],
                test_sr=test[best],
                candidate_train_rank=1 + sum(sr > sr[j]),
                candidate_test_rank=1 + sum(test > test[j]),
                candidate_sr=test[j],
            )
        )
    print(pd.DataFrame(checks).round(3))
    # Conditional null. Keep actual exposures and costs. Flip gross P&L together by week across the entire family.
    g = np.hstack(gross).reshape(len(keys), -1, 60).sum(-1)
    c = np.hstack(cost).reshape(len(keys), -1, 60).sum(-1)
    denom = np.sqrt((g * g).sum(1))
    true = (g - c).sum(1) / denom
    rng = np.random.default_rng(567)
    null = (rng.choice([-1, 1], size=(20000, g.shape[1])) @ g.T - c.sum(1)) / denom
    p = (1 + sum(null.max(1) >= true[j])) / 20001
    print("Conditional p after comparing", len(keys), "candidates", p)
    # Leave any one contiguous month of P&L out of the candidate.
    pooled = np.hstack(returns)[j].reshape(-1, 12)
    dropped = np.array(
        [np.delete(pooled, np.s_[i : i + 20], axis=0).ravel() for i in range(len(pooled) - 19)]
    )
    scores = np.sqrt(3024) * dropped.mean(1) / dropped.std(1, ddof=1)
    df = pd.read_csv(OUT.parents[1] / "extensions/results/stress.csv")
    stats = df[df.name == NAME]
    info = dict(
        weeks=g.shape[1],
        conditional_p=p,
        variants=len(keys),
        dropped_min=scores.min(),
        dropped_max=scores.max(),
        minimum_sr=stats.sharpe.min(),
        minimum_completed=stats.trades.min(),
        folds=checks,
    )
    print(info)
    assert (
        np.isfinite(true).all()
        and len(stats) == 12
        and stats.sharpe.min() > 0
        and stats.trades.min() >= 8
    )
    write(OUT / "stability.json", info)


if __name__ == "__main__":
    measure()
