"""Training sees a prefix. Prediction sees only columns from FeatureState.decision."""

from itertools import combinations

import numpy as np
from sklearn.linear_model import QuantileRegressor, Ridge

from .common import RESEARCH, clean
from .features import label
from .strategies import FULL_CONTROLS, RULES


def columns(frame):
    return {k: frame[k].to_numpy(dtype=float) for k in frame}


def design(x, model):
    hour = x["hour"].astype(int) - 8
    z = np.zeros(len(hour))
    a = np.column_stack([x.get(k, z) for k in model["fields"]] or [z])
    if "center" in model:
        a = (a - np.asarray(model["center"])[hour]) / np.asarray(model["scale"])[hour]
    if model.get("clock"):
        a = np.column_stack((a, np.eye(12)[hour]))
    if model.get("pairs"):
        a = np.column_stack([a] + [a[:, i] * a[:, j] for i, j in model["pairs"]])
    return a


def fit_linear(x, fields, y, mode, fit_rows):
    select = fit_rows & np.isfinite(y)
    model = dict(fields=fields, clock=mode in ("lagged", "current"))
    if mode == "surprise":
        raw = design(x, model)
        groups = [raw[select & (x["hour"] == h)] for h in range(8, 20)]
        model.update(
            center=np.array([g.mean(0) for g in groups]),
            scale=np.array([np.maximum(0.05, g.std(0)) for g in groups]),
        )
    if mode == "pairs":
        a = design(x, model)[select]
        support = a.T @ a
        pairs = [
            (i, j)
            for i, j in combinations(range(a.shape[1]), 2)
            if support[i, j] >= RESEARCH["min_support"]
        ]
        model["pairs"] = sorted(pairs, key=lambda p: -support[p])[: RESEARCH["max_pairs"]]
    predictors = design(x, model)
    fitted = Ridge(alpha=RESEARCH["ridge"]).fit(predictors[select], y[select])
    model.update(coef=fitted.coef_, intercept=fitted.intercept_)
    return model


def predict(x, model):
    return design(x, model) @ model["coef"] + model["intercept"]


def downside_features(x):
    return np.column_stack([abs(x["net"]), x["count"], x["risk"] / 40, abs(x["prior"]) / 40])


def fit(table, bars, full=True):
    x = columns(table)
    hours = x["hour"]
    y = label(bars, 1)
    by_hour = [y[hours == h] for h in range(8, 20)]
    model = dict(shock=[np.quantile(abs(r), 0.9) for r in by_hour])
    if not full:
        return clean(model)
    hour_mean = np.array([r.mean() for r in by_hour])
    calendar = np.zeros((5, 12))
    counts = np.zeros_like(calendar)
    for day, h in np.ndindex(calendar.shape):
        cell = y[(hours == h + 8) & (x["weekday"] == day)]
        counts[day, h] = len(cell)
        calendar[day, h] = cell.mean() if len(cell) >= RESEARCH["min_support"] else hour_mean[h]
    opening = hours == 8
    model.update(
        clock=hour_mean,
        calendar=calendar,
        counts=counts,
        same=np.quantile(abs(x["same"] - hour_mean[hours.astype(int) - 8]), 0.8),
        closing=np.quantile(abs(x["mom2"][opening]), 0.8),
        quiet=np.quantile(x["quiet"][26:], 0.25),
        trend=np.median(abs(x["mom60"][60:])),
    )
    # Drop columns seen only after the training cutoff.
    news = sorted(k for k in x if k.startswith("news:") and x[k].any())
    flags = sorted(
        k for k in x if k.startswith("flag:") and x[k][opening].sum() >= RESEARCH["min_support"]
    )
    lags = news + [f"lag{lag}:" + k for lag in (1, 2, 3, 6) for k in news]
    y3 = label(bars, 3)
    all_rows = np.ones(len(y), bool)
    for mode, fields, target, mask in [
        ("raw", news, y3, all_rows),
        ("surprise", news, y3, all_rows),
        ("current", news, y, all_rows),
        ("lagged", lags, y, all_rows),
        ("main", flags, y3, opening),
        ("pairs", flags, y3, opening),
    ]:
        model[mode] = fit_linear(x, fields, target, mode, mask)

    # Calibrate the shortfall threshold only on forward predictions.
    residuals = []
    folds = np.array_split(np.arange(len(y)), 5)
    for test in folds[1:]:
        past = np.arange(len(y)) < test[0]
        m = fit_linear(x, news, y, "current", past)
        residuals.extend((predict(x, m) - y)[test])
    model["residual"] = np.quantile(np.abs(residuals), 0.8)
    # N1 is parameter-free. Every opportunity is known before its outcome.
    eligible = opening & (x["after"] * x["pre"] > 0) & np.isfinite(y3)
    realised = (y3 * np.sign(x["pre"]))[eligible]
    if len(realised) >= RESEARCH["min_support"]:
        model["tail"] = np.quantile(realised, 0.1)
        model["quantiles"] = []
        for q in (0.1, 0.5, 0.9):
            estimator = QuantileRegressor(quantile=q, alpha=0.01, solver="highs")
            estimator.fit(downside_features(x)[eligible], realised)
            model["quantiles"].append([estimator.intercept_, *estimator.coef_])
    return clean(model)


def scores(x, m, multiplier=1.0, previous_prediction=None):
    hour = x["hour"].astype(int)
    slot = hour - 8
    opening = hour == 8
    prior = x["prior"]
    direction = np.sign(prior)
    prior_slot = np.maximum(0, x["prior_hour"].astype(int) - 8)
    shock = (abs(prior) > np.asarray(m["shock"])[prior_slot] * multiplier) & (x["prior_hour"] >= 8)
    intraday = shock & (x["prior_hour"] > 8)
    quiet = intraday & (x["prior_count"] == 0)
    aligned = intraday & (x["prior_news"] * prior > 0)
    agreed = opening & (x["pre"] * x["after"] > 0)
    zeros = np.zeros(len(hour))
    signals = {
        "N1": agreed * np.sign(x["pre"]),
        "C1": (hour == 19) * np.sign(x["opening"]),
        "P1": x.get("failure", zeros),
        "X1": direction * (aligned.astype(int) - quiet.astype(int)),
        "flat": zeros,
        "long": zeros + 1,
        "continue": direction,
        "fade": -direction,
        "sentiment": np.sign(x["net"]),
        "pool": opening * np.sign(x["net"]),
        "last": (hour == 19) * direction,
        "follow": intraday * direction,
        "aligned": aligned * direction,
        "silent": -direction * quiet,
    }
    if "clock" not in m:
        return signals

    def trade(forecast):
        return np.sign(forecast) * (abs(forecast) > 5 * multiplier)

    typical = np.asarray(m["clock"])[slot]
    cell = (x["weekday"].astype(int), slot)
    raw = np.asarray(m["calendar"])[cell]
    n = np.asarray(m["counts"])[cell]
    surprise = x["same"] - typical
    forecast = predict(x, m["current"])
    previous = np.r_[0.0, forecast[:-1]] if previous_prediction is None else previous_prediction
    residual = previous - prior
    trend = np.sign(x["mom60"])
    single = x.get("single", zeros) * (hour != 8)
    signals.update(
        {
            "raw": trade(predict(x, m["raw"])),
            "N2": trade(predict(x, m["surprise"])),
            "single": single,
            "N3": single * x.get("fresh", zeros),
            "N4": trade(predict(x, m["lagged"])),
            "current": trade(forecast),
            "C2": np.sign(surprise) * (abs(surprise) > m["same"] * multiplier),
            "five": np.sign(x["mom5"]),
            "hour": trade(typical),
            "unshrunk": trade(raw),
            "C3": trade(typical + (raw - typical) * n / (n + 40)),
            "C4": -opening.astype(int)
            * np.sign(x["mom2"])
            * (abs(x["mom2"]) > m["closing"] * multiplier),
            "open": opening * np.sign(x["net"]),
            "P2": x["breakout"] * (x["quiet"] < m["quiet"] * multiplier),
            "break": x["breakout"],
            "P3": trend * (trend * x["mom3"] < 0) * (abs(x["mom60"]) > m["trend"] * multiplier),
            "trend": trend,
            "reverse": -np.sign(x["mom3"]),
            "P4": -direction * shock * x["loud"],
            "shock": -direction * shock,
            "X2": np.sign(residual) * (abs(residual) > m["residual"] * multiplier),
            "fade2": -direction,
            "shockfade": -direction * intraday,
            "X3": opening * trade(predict(x, m["pairs"])),
            "main": opening * trade(predict(x, m["main"])),
            "X4": zeros,
            "_prediction": forecast,
        }
    )
    if "tail" in m:
        design_q = np.column_stack((zeros + 1, downside_features(x)))
        lower, median, _upper = np.sort(design_q @ np.asarray(m["quantiles"]).T, axis=1).T
        signals["X4"] = signals["N1"] * (median > 5 * multiplier) * (lower > m["tail"])
    return signals


def horizon(name):
    return RULES[name][0] if name in RULES else FULL_CONTROLS[name]


class StrategyEngine:
    def __init__(self, name, hold=None):
        self.name = name
        self.hold = hold or horizon(name)
        self.expiry = 0
        self.target = 0

    def on_tick(self, i, signal, allowed=True):
        if i == 0 or not allowed:
            if i >= self.expiry:
                self.target = 0
            return self.target
        if self.name == "long":
            return 1
        if i == self.expiry:
            self.target = 0
        elif i > self.expiry and signal:
            self.target = int(np.sign(signal))
            self.expiry = i + self.hold
        return self.target


def targets(name, signals, hold=None, lag=0, lost=()):
    engine = StrategyEngine(name, hold)
    missing = set(lost)
    result = np.zeros(len(signals), dtype=int)
    for i, signal in enumerate(signals):
        result[i] = engine.on_tick(i, signal, i not in missing)
    if lag:
        # Delay the whole scheduled round trip. Never resurrect an expired one-bar entry.
        shifted = np.zeros_like(result)
        if engine.hold > lag or name == "long":
            shifted[lag:] = result[:-lag]
        return shifted
    return result
