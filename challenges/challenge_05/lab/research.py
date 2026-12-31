"""C5 strategy experiments. Default execution stops before the last 170 days."""

import numpy as np
import pandas as pd

from harness.metrics import sharpe, summary
from harness.sim import PaperExchange

from .data import OUT, SPLIT, load


def opening(n, idx):
    s = n[n.window != "intraday"].copy()
    assert s.tradable_from_bar.dt.hour.eq(8).all()
    s["signed"] = np.where(s.sentiment == "positive", 1, -1)
    s["weight"] = s.signed * (1000 * s.strength).round().astype(int)

    def get(key):
        return (
            s.groupby([s.tradable_from_bar.dt.normalize(), s.category.str[:4]])[key]
            .sum()
            .unstack(fill_value=0)
            .reindex(idx, fill_value=0)
        )

    return get("weight"), get("signed")


def calendar(a):
    return np.select(
        [a.index.dayofweek == i for i in (0, 1, 2, 4)],
        [
            (a[k].gt(0) * 2 - 1) * v
            for k, v in [("PHYS_pre-", -1), ("MACR_aft-", -1), ("TRAD_pre+", 1), ("INVE_aft+", 1)]
        ],
    )


def schedule(q, h=1):
    return (np.asarray(q)[:, None] * (np.arange(12) < h)).astype(int).ravel()


def plans(b, n, a):
    w, s = opening(n, a.index)
    f = w.INVE - 400
    d = w.SUPP
    z = f + 2 * d

    def lots(x, lo, hi=100000):
        return np.sign(x) * ((abs(x) >= lo).astype(int) + (abs(x) >= hi).astype(int))

    targets = {
        "old_weekdays": schedule(calendar(a), 12),
        "supply_count": schedule(np.sign(s.SUPP)),
        "supply": schedule(lots(d, 250)),
        "inventory": schedule(lots(f, 500)),
        "supply_day": schedule(lots(d, 250), 12),
        "inventory_day": schedule(lots(f, 500), 12),
        "macro_trade": schedule(np.sign(s.MACR) + np.sign(s.TRAD), 12),
        "physical_pair": schedule(lots(z, 500, 1000)),
        "pair_one_lot": schedule(lots(z, 500)),
        "pair_high": schedule(lots(z, 1000)),
        "equal_weight": schedule(lots(f + d, 500, 1000)),
        "pair_two_hours": schedule(lots(z, 500, 1000), 2),
        "pair_day": schedule(lots(z, 500, 1000), 12),
        "pair_and_production": schedule(lots(z + w.PROD, 500, 1000)),
        "pair_and_macro": schedule(lots(z + w.MACR + 400, 500, 1000)),
        "pair_unweighted": schedule(np.sign(s.INVE - 1 + 2 * s.SUPP)),
        "energy_lag": schedule(np.sign(w.ENER.shift(2, fill_value=0)), 12),
        "demand_lag": schedule(-np.sign(w.PHYS.shift(2, fill_value=0) + 400), 12),
    }
    p = b.open.iloc[::12]
    for j in [1, 2, 5, 20]:
        targets[f"momentum_{j}"] = schedule(np.sign(p.diff(j).fillna(0)), 12)
    targets["fade_20"] = -targets["momentum_20"]
    return targets


def run(b, q, lo, fee=2.5, delay=0, exit_delay=0):
    m = b.iloc[lo * 12 : (lo + 170) * 12]
    assert len(m) == 2040
    target = q[lo * 12 : (lo + 170) * 12].copy()
    target[0] = 0
    if delay:
        target = np.r_[np.zeros(delay, dtype=int), target[:-delay]]
    if exit_delay:
        target = np.where(target == 0, np.r_[0, target[:-1]], target)
    sim = PaperExchange(fee=fee).run(m.open.values, m.close.values, target)
    np.testing.assert_array_equal(sim.positions, target)
    assert not sim.rejected
    pnl = 25 * (
        (m.close.values - m.open.values) * target
        - m.open.values * abs(np.diff(target, prepend=0)) * fee * 1e-4
    )
    np.testing.assert_allclose(np.diff(sim.equity), pnl, atol=1e-7)
    return sim


def table(b, targets, starts):
    rows = []
    for name, q in targets.items():
        for label, args in {
            "base": (),
            "double": (5,),
            "lag": (2.5, 1),
            "slow_exit": (2.5, 0, 1),
        }.items():
            paths = []
            for lo in starts:
                sim = run(b, q, lo, *args)
                paths.append(sim.returns)
                rows.append(
                    dict(
                        rule=name,
                        scenario=label,
                        day=lo,
                        first=b.index[12 * lo],
                        net=sim.equity[-1] - 1e6,
                        **summary(sim),
                    )
                )
    return pd.DataFrame(rows)


def study():
    b, n, _y, a = load()
    starts = [SPLIT - 340, SPLIT - 170]
    pp = plans(b, n, a)
    df = table(b, pp, starts)
    df.to_csv(OUT / "development.csv", index=False)
    print(df.pivot(index="rule", columns=["scenario", "day"], values="sharpe").round(2).to_string())
    w, _ = opening(n, a.index)
    rows = []
    for start in range(36, SPLIT, 170):
        for name in ["physical_pair", "supply", "inventory", "old_weekdays"]:
            sim = run(b, pp[name], start)
            rows.append(dict(name=name, start=start, first=a.index[start], **summary(sim)))
    pd.DataFrame(rows).to_csv(OUT / "regimes.csv", index=False)
    print(pd.DataFrame(rows).pivot(index="first", columns="name", values="sharpe").round(2))
    tests = []
    for ratio in (1, 1.5, 2, 2.5, 3):
        score = w.INVE - 400 + ratio * w.SUPP
        for cut in (300, 400, 500, 600, 700, 800, 900, 1000):
            lots = np.sign(score) * (
                (score.abs() >= cut).astype(int) + (score.abs() >= 2 * cut).astype(int)
            )
            sims = [run(b, schedule(lots), i) for i in starts]
            tests.append(
                dict(
                    ratio=ratio,
                    threshold=cut,
                    sharpe=sharpe(np.concatenate([sim.returns for sim in sims])),
                    min_trades=min(sim.trades for sim in sims),
                )
            )
    grid = pd.DataFrame(tests)
    print(grid.pivot(index="threshold", columns="ratio", values="sharpe").round(2))
    grid.to_csv(OUT / "sensitivity.csv", index=False)


if __name__ == "__main__":
    study()
