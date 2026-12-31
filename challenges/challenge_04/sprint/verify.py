"""Offline causal replay and stress test using common availability masks."""

from itertools import product

import numpy as np
import pandas as pd

from challenges.challenge_04.bot.verify import inputs
from challenges.challenge_04.lab.evidence import bootstrap
from harness.sim import PaperExchange

from .demand import demand
from .experimental import OfflinePolicy
from .study import OUT, books, paths, sr

KEYS = ["armed", "conflict", "conflict_pre_8_14", "conflict_pre_8_16"]


def emissions(b, n, start):
    first, opening, warning, ticks = inputs(b, n, start)
    states = [OfflinePolicy(first, opening, warning, h) for h in [14, 16]]
    q = [[0], [0]]
    for msg in ticks:
        for policy, seq in zip(states, q, strict=True):
            target = policy.tick(msg)
            if target is not None:
                seq.append(target)
    return np.asarray(q)


def trials(b, plans, law, rng):
    op = b.open.values[-6120:].reshape(3, 2040)
    cl = b.close.values[-6120:].reshape(3, 2040)
    half = b.avg_spread_usd.values[-6120:].reshape(3, 2040) / 2
    out = []
    for _ in range(300):
        # Failed opportunities leave the previous position unchanged.
        miss = rng.random(op.shape) < law
        for row in range(3):
            i = rng.integers(1, 2016)
            miss[row, i : i + 24] = True
        update = np.maximum.accumulate(np.where(miss, 0, np.arange(2040)), axis=-1)
        q = np.take_along_axis(plans, update[None], axis=-1)
        delta = abs(np.diff(q, prepend=0, axis=-1))
        cost = half + 0.5 * rng.binomial(1, 0.5, op.shape)
        pnl = 25 * ((cl - op) * q - cost * delta)
        equity = 1e6 + pnl.cumsum(axis=-1)
        out.append(sr((pnl / (equity - pnl)).reshape(len(q), -1)))
    return np.stack(out)


def main():
    scores = []
    checks = []
    dist = []
    for name, args in books().items():
        b, n, _f, _r = args
        ps = demand(args)
        q = np.stack([ps[k] for k in KEYS])
        paths0 = paths(b, q)
        for i, start in enumerate(range(432, len(b), 2040)):
            seq = emissions(b, n, start)
            block = b.iloc[start : start + 2040]
            z = q[:, start : start + 2040].copy()
            z[:, 0] = 0
            np.testing.assert_array_equal(seq, z[2:])
            for j, key in enumerate(KEYS):
                sim = PaperExchange().run(block.open.values, block.close.values, z[j])
                assert not sim.rejected and sim.trades >= 8
                np.testing.assert_allclose(sim.returns, paths0[j, i], atol=1e-13)
                pnl = np.diff(sim.equity).reshape(-1, 12).sum(1)
                if j == 0:
                    ref = pnl
                change = pnl - ref
                scores.append(
                    dict(
                        tape=name,
                        rule=key,
                        fold=i + 1,
                        sr=sr(sim.returns),
                        trades=sim.trades,
                        turnover=sim.turnover,
                        net=pnl.sum(),
                        dd=max(1 - sim.equity / np.maximum.accumulate(sim.equity)),
                        added=change.sum(),
                        increment_without_best3=np.sort(change)[:-3].sum(),
                        changed_days=np.sum(
                            np.any(z[j].reshape(-1, 12) != z[0].reshape(-1, 12), axis=1)
                        ),
                    )
                )
        for label, fee, lag in [("base", 2.5, 0), ("stress", 5, 1)]:
            x = paths(b, q, fee, lag)
            for j, key in enumerate(KEYS[1:], 1):
                for width, rounds in product([5, 10], [9, 3, 1]):
                    y = x[[0, j], -rounds:]
                    lo, hi = bootstrap(y, width)
                    checks.append(
                        dict(
                            tape=name,
                            case=label,
                            rule=key,
                            rounds=rounds,
                            days=width,
                            baseline=sr(y[0].ravel()),
                            candidate=sr(y[1].ravel()),
                            lower=lo,
                            upper=hi,
                        )
                    )
        recent = q[:, -6120:].copy().reshape(len(q), 3, 2040)
        recent[:, :, 0] = 0
        for prob in [0.05, 0.2]:
            sample = trials(b, recent, prob, np.random.default_rng(932))
            for j, key in enumerate(KEYS):
                gap = sample[:, j] - sample[:, 0]
                dist.append(
                    dict(
                        tape=name,
                        rule=key,
                        miss=prob,
                        sr_median=np.median(sample[:, j]),
                        increment=np.median(gap),
                        p05=np.quantile(gap, 0.05),
                        p95=np.quantile(gap, 0.95),
                        fraction_better=np.mean(gap > 0),
                    )
                )
    for title, records in [("folds", scores), ("paired", checks), ("outages", dist)]:
        pd.DataFrame(records).to_csv(OUT / f"{title}.csv", index=False)
    print("Both experimental policies reproduced all 18 rounds each.")


if __name__ == "__main__":
    main()
