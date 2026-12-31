import numpy as np

from .common import MARKET

ANNUAL = np.sqrt(252 * 12)


def sharpe(returns):
    x = np.asarray(returns)
    if len(x) < 2 or np.ptp(x) == 0:
        return np.nan
    return float(ANNUAL * x.mean() / x.std(ddof=1))


def points(sr, trades, low, high):
    if not trades:
        return 0.0
    if not np.isfinite(sr) or low is None or high is None:
        return None
    raw = 50 if low == high else 1 + 99 * (np.clip(sr, -10, 10) - low) / (high - low)
    return round(float(np.clip(raw, 1, 100) * min(trades / MARKET["minimum"], 1)), 2)


def challenge_total(results):
    ranked = sorted(results, key=lambda x: (x["points"], x["return_pct"]), reverse=True)[:11]
    return sum(x["points"] for x in ranked), sum(x["return_pct"] for x in ranked)


def summary(path):
    equity = path.equity
    r = path.returns
    sr = sharpe(r)
    z = (r - r.mean()) / r.std() if r.std() else np.zeros_like(r)
    return dict(
        sharpe=sr,
        capped=float(np.clip(sr, -10, 10)),
        trades=path.trades,
        trade_factor=min(1, path.trades / MARKET["minimum"]),
        fills=path.fill_count,
        turnover=path.turnover,
        fees=path.fees,
        return_pct=100 * (equity[-1] / equity[0] - 1),
        drawdown_pct=100 * np.max(1 - equity / np.maximum.accumulate(equity)),
        exposure=float(np.mean(path.positions != 0)),
        rejected=path.rejected,
        skew=np.mean(z**3),
        kurtosis_pearson=np.mean(z**4),
        backend=path.backend,
        fallback=path.fallback,
    )
