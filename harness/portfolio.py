"""Development-only ensemble diagnostics. Never promote an unvalidated blend automatically."""

from functools import partial

import numpy as np
from sklearn.covariance import LedoitWolf

from .common import CONFIG, MARKET
from .execution import capacity
from .sim import PaperExchange


def blend_weights(returns, method):
    cov = LedoitWolf().fit(returns).covariance_
    inv_risk = 1 / np.sqrt(np.maximum(np.diag(cov), 1e-18))
    if method == "equal_risk":
        raw = inv_risk
    else:
        raw = np.maximum(0, np.linalg.pinv(cov) @ returns.mean(axis=0))
        if not raw.any():
            raw = inv_risk
    return raw / raw.sum()


def optimise(forecast, sigma, mid, equity, holding, power, hysteresis, penalty, cap):
    """Compare feasible lots in dollars. Forecast and conditional volatility are in bp."""
    limit = min(cap, capacity(equity, mid, fraction=CONFIG["sizing"]["exposure"]))
    if not limit or not forecast:
        return 0
    sigma = max(CONFIG["sizing"]["floor_bp"], sigma)
    per_bp = mid * MARKET["lot"] / 10000
    risk = penalty * (sigma / 40) ** power

    def utility(q):
        return per_bp * (q * forecast - MARKET["fee"] * abs(q - holding) - risk * q * q)

    if abs(holding) <= limit and abs(forecast / (2 * risk) - holding) < hysteresis:
        return holding
    return max(range(-limit, limit + 1), key=lambda q: (utility(q), -abs(q - holding), -abs(q)))


def sized_path(bars, signal, sigma, power=1.0, hysteresis=0.65, penalty=4.0, cap=2):
    book = PaperExchange()
    for i, (p, c, edge, risk) in enumerate(zip(bars.open, bars.close, signal, sigma, strict=True)):
        q = optimise(edge, risk, p, book.equity(p), book.position, power, hysteresis, penalty, cap)
        book.submit(i, q, p)
        book.mark(c)
    return book.finish(c)


def compare_blends(history, table, paths, holdings, offsets, registry):
    """Fit covariance and directional payoffs only on earlier development blocks."""
    # The four discovery families are fixed in advance.
    ids = CONFIG["research"]["sprint"]
    r = np.column_stack([paths[k] for k in ids])
    q = np.column_stack([np.concatenate(holdings[k]) for k in ids])
    records = []
    block = offsets[1] - offsets[0]
    future = history.bars.iloc[offsets[0] : offsets[-1]]
    bps = (future.close / future.open - 1).to_numpy() * 1e4
    for i, start in enumerate(offsets[1:-1], 1):
        t = i * block
        past = q[:t]
        # Signed mean one-hour return by age of the held signal.
        age = np.zeros_like(q)
        for j in range(1, t + block):
            age[j] = np.where(q[j] * q[j - 1] > 0, age[j - 1] + 1, 0)
        estimate = np.zeros((block, len(ids)))
        for a in np.unique(age[t : t + block]):
            active = (age[:t] == a) & (past != 0)
            mu = ((past * active).T @ bps[:t]) / (active.sum(0) + 20)
            estimate += np.where(age[t : t + block] == a, q[t : t + block] * mu, 0)
        bars = future.iloc[t : t + block]
        risk = table.risk.iloc[start : start + block].values
        for style in ("equal_risk", "shrinkage"):
            weights = blend_weights(r[:t], style)
            for exclude in [None, *range(len(ids))]:
                use = weights.copy()
                if exclude is not None:
                    use[exclude] = 0
                    if use.sum():
                        use /= use.sum()
                forecast = estimate @ use
                variants = (
                    [(1.0, 0.65, 4.0)]
                    if exclude is not None
                    else [
                        (p, h, penalty)
                        for p in (1.0, 1.5, 2.0)
                        for h in (0.0, 0.65)
                        for penalty in (2.0, 4.0)
                    ]
                )
                for power, hysteresis, penalty in variants:
                    info = dict(
                        rule=style,
                        family="portfolio",
                        parent=ids,
                        fold=i,
                        start=start,
                        stop=start + block,
                        scenario="development only",
                        params=dict(
                            power=power,
                            hysteresis=hysteresis,
                            penalty=penalty,
                            omit=ids[exclude] if exclude is not None else None,
                        ),
                    )

                    evaluate = partial(sized_path, bars, forecast, risk, power, hysteresis, penalty)

                    row, _ = registry.evaluate(info, evaluate)
                    records.append(
                        dict(
                            style=style,
                            fold=i,
                            weights=dict(zip(ids, use, strict=True)),
                            **info["params"],
                            sharpe=row["sharpe"],
                            trades=row["trades"],
                            fees=row["fees"],
                        )
                    )
    return records
