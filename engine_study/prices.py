"""Approximate latent daily volatility, hourly seasonality, and optional opening drift."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import digamma, logsumexp, polygamma
from scipy.stats import norm

from .data import OUT, returns


def clock_model(y):
    profile = np.sqrt(np.mean(y**2, axis=0))
    profile /= np.sqrt(np.mean(profile**2))
    # For 12 Gaussian bars the measurement error of log daily RMS is known.
    measured = 0.5 * np.log(np.mean((y / profile) ** 2, axis=1))
    mu = measured.mean() - 0.5 * (digamma(6) - np.log(6))
    var = max(0.002, measured.var() - 0.25 * polygamma(1, 6))
    lags = np.arange(1, 21)
    cov = np.array([np.cov(measured[:-i], measured[i:])[0, 1] for i in lags])
    rho = minimize_scalar(
        lambda r: np.sum((cov - var * r**lags) ** 2), bounds=(0, 0.999), method="bounded"
    ).x
    return profile, mu, var, rho


def filter_days(y, profile, mu, var, rho):
    grid = np.linspace(mu - 5 * np.sqrt(var), mu + 5 * np.sqrt(var), 161)
    edges = (grid[:-1] + grid[1:]) / 2
    conditional = mu + rho * (grid - mu)
    cdf = norm.cdf((edges[None] - conditional[:, None]) / np.sqrt(var * (1 - rho * rho)))
    trans = np.diff(cdf, prepend=0, append=1, axis=1)
    prior = np.diff(norm.cdf((edges - mu) / np.sqrt(var)), prepend=0, append=1)
    scale = np.exp(grid)
    ll = []
    forecast = []
    constant = -6 * np.log(2 * np.pi) - np.log(profile).sum()
    for x in y:
        forecast.append(prior @ (scale**2))
        joint = (
            np.log(prior.clip(1e-300))
            + constant
            - 12 * grid
            - 0.5 * ((x / profile) ** 2).sum() / scale**2
        )
        ll.append(logsumexp(joint))
        prior = np.exp(joint - ll[-1]) @ trans
    return np.array(ll), np.array(forecast), grid, prior


def moving_signals(f):
    def has(k):
        return f[k].gt(0).to_numpy(dtype=float)

    return np.column_stack(
        [has("INVE_pre-"), has("INVE_pre+"), has("INVE_aft+"), np.r_[0, has("INVE_int+")[:-1]]]
    )


def fit_drift(f, y):
    x = moving_signals(f)
    avg = x.mean(axis=0)
    a = x - avg
    coefs = np.linalg.solve(a.T @ a + 40 * np.eye(a.shape[1]), a.T @ y.sum(axis=1))
    return avg, coefs


def live_drift(training, days):
    train, _, f = training
    y = returns(train)
    avg, coefs = fit_drift(f.iloc[-510:], y[-510:])
    return (moving_signals(pd.concat([f.tail(1), days]))[1:] - avg) @ coefs


def compare(data):
    results = []
    for key in ["C3", "C4"]:
        (b, _, _f), (live, _, tab) = data[key]
        h = returns(b)
        live_returns = returns(live)
        base = h[-510:]
        params = clock_model(base)
        profile, mu, var, rho = params
        full = np.vstack([base, live_returns])
        ll, forecast, _, _ = filter_days(full, *params)
        # Same parameters, but lose all information about the final historical state.
        reset_ll, reset_forecast, _, _ = filter_days(live_returns, *params)
        predicted = forecast[-len(live_returns) :]
        sig = np.sqrt(np.mean(base**2))
        rms = np.sqrt(np.mean(live_returns**2, axis=1))
        avg = norm.logpdf(live_returns, scale=sig).sum()
        clock = norm.logpdf(live_returns, scale=sig * profile).sum()
        actual_profile = np.sqrt(np.mean(live_returns**2, axis=0))
        results.append(
            dict(
                market=key,
                prior_hourly_sd=base.std(),
                live_hourly_sd=live_returns.std(),
                profile_corr=np.corrcoef(profile, actual_profile)[0, 1],
                latent_log_mean=mu,
                latent_log_sd=np.sqrt(var),
                persistence=rho,
                constant_ll=avg,
                clock_ll=clock,
                adaptive_ll=ll[-len(live_returns) :].sum(),
                carry_vs_reset_ll=(ll[-len(live_returns) :] - reset_ll).sum(),
                first_carried_rms=np.sqrt(predicted[0]),
                first_reset_rms=np.sqrt(reset_forecast[0]),
                first_actual_rms=rms[0],
                rms_correlation=np.corrcoef(np.sqrt(predicted), rms)[0, 1],
                constant_rmse=np.mean((rms - sig) ** 2) ** 0.5,
                adaptive_rmse=np.mean((rms - np.sqrt(predicted)) ** 2) ** 0.5,
            )
        )
        pd.DataFrame(
            dict(date=tab.index, actual_rms=rms, predicted_rms=np.sqrt(predicted), constant=sig)
        ).to_csv(OUT / f"{key}_volatility.csv", index=False)
        pd.DataFrame(
            dict(
                hour=range(8, 20),
                historical_sd=base.std(0),
                live_sd=live_returns.std(0),
                ratio=profile,
            )
        ).to_csv(OUT / f"{key}_hours.csv", index=False)
    print(pd.DataFrame(results).round(3).T)
    pd.DataFrame(results).to_csv(OUT / "model.csv", index=False)


def simulate(training, dates, counts, rng, paths=1, use_news=False):
    b = training[0]
    y = returns(b)[-510:]
    params = clock_model(y)
    profile, mu, var, rho = params
    _, _, grid, prior = filter_days(y, *params)
    state = rng.choice(grid, size=paths, p=prior)
    drift = live_drift(training, counts) if use_news else np.zeros(len(dates))
    out = np.empty((paths, len(dates), 12))
    for i in range(len(dates)):
        out[:, i, :] = drift[i] / 12 + np.exp(state[:, None]) * profile * rng.normal(
            size=(paths, 12)
        )
        state = mu + rho * (state - mu) + np.sqrt(var * (1 - rho**2)) * rng.normal(size=paths)
    return out


def simulate_test(data):
    from challenges.challenge_04.lab.links import links
    from challenges.challenge_04.lab.policy import RULE

    training, (live, _, counts) = data["C4"]
    rows = []
    true = returns(live)
    target = links(None, None, counts, None)[RULE].copy()
    target[0] = 0
    delta = np.abs(np.diff(target, prepend=0))

    def metrics(x):
        v = x.reshape(len(x), -1)
        close = live.open.iat[0] * np.exp(v.cumsum(1) * 0.0001)
        op = np.column_stack([np.full(len(x), live.open.iat[0]), close[:, :-1]])
        pnl = 25 * ((close - op) * target - op * delta * 0.00025)
        eq = 1e6 + pnl.cumsum(1)
        ret = pnl / (eq - pnl)
        return dict(
            hourly_sd=v.std(1),
            daily_sd=x.sum(axis=2).std(1),
            underlying_pct=(close[:, -1] / live.open.iat[0] - 1) * 100,
            net=pnl.sum(1),
            sharpe=np.sqrt(3024) * ret.mean(1) / ret.std(1, ddof=1),
        )

    observed = metrics(true[None])
    for mode in [False, True]:
        rng = np.random.default_rng(497)
        parts = [
            metrics(simulate(training, counts.index, counts, rng, 250, mode)) for _ in range(20)
        ]
        for k, v in observed.items():
            sims = np.concatenate([x[k] for x in parts])
            lo, med, hi = np.quantile(sims, [0.025, 0.5, 0.975])
            rows.append(
                dict(
                    model="inventory" if mode else "zero_drift",
                    metric=k,
                    observed=v[0],
                    low=lo,
                    median=med,
                    high=hi,
                    percentile=100 * np.mean(sims <= v[0]),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "simulation.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def directional(data):
    train, (live, _, counts) = data["C4"]
    b, _, _f = train
    actual = returns(live).sum(1)
    history = returns(b).sum(1)
    calendar = np.select(
        [counts.index.dayofweek == 3, counts.index.dayofweek == 4],
        [1 - 2 * counts["SUPP_aft+"].gt(0), 2 * counts["ENER_pre+"].gt(0) - 1],
        default=0,
    )
    preds = {
        "zero": np.zeros(len(actual)),
        "previous day": np.r_[history[-1], actual[:-1]],
        "calendar": calendar * 110,
        "inventory": live_drift(train, counts),
    }
    out = []
    for k, x in preds.items():
        use = x != 0
        out.append(
            dict(
                model=k,
                rmse=np.mean((actual - x) ** 2) ** 0.5,
                active=use.sum(),
                correct=np.sum(x * actual > 0),
                correlation=np.corrcoef(x, actual)[0, 1] if use.any() else np.nan,
            )
        )
    pd.DataFrame(out).to_csv(OUT / "direction.csv", index=False)
    print(pd.DataFrame(out).round(3))
