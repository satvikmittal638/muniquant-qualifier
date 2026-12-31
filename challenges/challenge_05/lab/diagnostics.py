"""Post-test analyses. None of these results reopens the reserved period."""

from itertools import permutations

import numpy as np
import pandas as pd

from harness.metrics import sharpe

from .data import DAYS, OUT, load
from .research import opening, plans, run, schedule
from .validation import STARTS, trials


def inventory(n, a):
    weights, _ = opening(n, a.index)
    ix = weights.INVE - 400
    return schedule(np.sign(ix) * (ix.abs() >= 1000))


def null_search(w, y):
    # Week sign flips preserve the magnitudes and the within-week return structure.
    # Compare to a defined family, not to the entire exploratory search.
    mu = (w.iloc[:1000].mean() / 100).round() * 100
    centered = (w - mu).iloc[-510:]
    universe = {k: centered[k] for k in centered}
    universe.update(
        {k + "+2" + j: centered[k] + 2 * centered[j] for k, j in permutations(centered, 2)}
    )
    cols = {}
    for name, x in universe.items():
        for cutoff in (300, 400, 500, 600, 700, 800, 900, 1000):
            q = np.where(np.abs(x) >= cutoff, np.sign(x), 0)
            q[::170] = 0
            if np.count_nonzero(q) >= 24:
                cols[name + str(cutoff)] = q
    sig = pd.DataFrame(cols, index=centered.index)
    gross = (sig.to_numpy() * y[-510:, 0, None]).reshape(102, 5, -1).sum(1)
    denom = np.sqrt((gross**2).sum(0))
    t = gross.sum(0) / denom
    rng = np.random.default_rng(421)
    keys = ["INVE1000", "INVE+2SUPP1000"]
    index = [sig.columns.get_loc(k) for k in keys]
    n = 20000
    maxima = []
    specific = []
    for _ in range(n // 500):
        out = rng.choice([-1, 1], (500, 102)) @ gross / denom
        maxima.append(abs(out).max(1))
        specific.append(abs(out[:, index]))
    maxima = np.concatenate(maxima)
    specific = np.concatenate(specific)
    return pd.DataFrame(
        [
            dict(
                key=k,
                signals=len(t),
                flips=n,
                stat=t[i],
                individual=(1 + np.sum(specific[:, j] >= abs(t[i]))) / (n + 1),
                family=(1 + np.sum(maxima >= abs(t[i]))) / (n + 1),
            )
            for j, (k, i) in enumerate(zip(keys, index, strict=True))
        ]
    )


def stress(b, q):
    # Resample entire game weeks. Simulate missed entries and a delayed exit separately.
    rng = np.random.default_rng(81)
    o = b.open.values[-6120:].reshape(-1, 12)
    c = b.close.values[-6120:].reshape(-1, 12)
    p = q[-6120::12].copy()
    p[::170] = 0
    rows = []
    for miss, late in [(0, 0), (0.1, 0.1), (0.25, 0.25)]:
        stats = []
        for _ in range(20):
            weeks = rng.integers(102, size=(500, 34))
            j = (weeks[:, :, None] * 5 + np.arange(5)).reshape(500, 170)
            pos = p[j] * (rng.random(j.shape) >= miss)
            pos[:, 0] = 0
            ex = (rng.random(j.shape) < late).astype(int)
            entry = o[j, 0]
            sell = c[j, ex]
            net = 25 * (pos * (sell - entry) - 0.00025 * abs(pos) * (entry + sell))
            stats.append(np.column_stack([net.sum(1), np.count_nonzero(pos, axis=1)]))
        pnl, trades = np.vstack(stats).T
        rows.append(
            dict(
                miss=miss,
                late_exit=late,
                paths=len(pnl),
                below_minimum=np.mean(trades < 8),
                loss_or_flat=np.mean(pnl <= 0),
                q025=np.quantile(pnl, 0.025),
                median=np.median(pnl),
                q975=np.quantile(pnl, 0.975),
            )
        )
    return pd.DataFrame(rows)


def main():
    b, n, y, a = load(DAYS)
    w, _ = opening(n, a.index)
    candidates = plans(b, n, a)
    combo = candidates["pair_high"]
    inv = inventory(n, a)
    rows = []
    attr = []
    risk = []
    trades = []
    for key, q in [("pair_high", combo), ("inventory_only", inv)]:
        risk.append(stress(b, q).assign(rule=key))
        for start in range(36, DAYS, 170):
            rows.extend(dict(rule=key, **d) for d in trials(b, q, start))
            if start < STARTS[0]:
                continue
            sim = run(b, q, start)
            for j in np.flatnonzero(sim.positions[::12]):
                i = start + j
                net = sim.equity[12 * (j + 1)] - sim.equity[12 * j]
                trades.append(
                    dict(
                        rule=key,
                        start=start,
                        date=a.index[i],
                        lots=int(sim.positions[12 * j]),
                        inventory=w.INVE.iat[i] / 1000,
                        supply=w.SUPP.iat[i] / 1000,
                        net=net,
                        entry=b.open.iat[12 * i],
                        exit=b.close.iat[12 * i],
                    )
                )
    for key, q in candidates.items():
        paths = [run(b, q, i) for i in STARTS]
        attr.append(
            dict(
                rule=key,
                dev1=sharpe(paths[0].returns),
                dev2=sharpe(paths[1].returns),
                retrospective=sharpe(paths[2].returns),
            )
        )
    pd.DataFrame(attr).to_csv(OUT / "after_review.csv", index=False)
    trades = pd.DataFrame(trades)
    trades.to_csv(OUT / "trades.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "diagnostic_windows.csv", index=False)
    risk = pd.concat(risk)
    risk.to_csv(OUT / "week_stress.csv", index=False)
    null = null_search(w, y)
    null.to_csv(OUT / "family_test.csv", index=False)
    print(null.round(5).to_string(index=False))
    print(risk.round(3).to_string(index=False))
    print(
        df[(df.rule == "inventory_only") & (df.start >= 1056)][
            [
                "start",
                "scenario",
                "net",
                "trades",
                "sharpe",
                "hit_rate_pct",
                "drawdown_pct",
                "ex_best_three",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(trades.groupby(["rule", "start", trades.supply.ne(0)]).net.agg(["sum", "size"]).round(2))
    sens = []
    for cutoff in [500, 600, 700, 800, 900, 950, 1000, 1050, 1100, 1200]:
        score = w.INVE - 400
        pos = schedule(np.sign(score) * (abs(score) >= cutoff))
        for i in STARTS:
            sim = run(b, pos, i)
            sens.append(
                dict(cutoff=cutoff / 1000, start=i, trades=sim.trades, sharpe=sharpe(sim.returns))
            )
    pd.DataFrame(sens).to_csv(OUT / "inventory_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
