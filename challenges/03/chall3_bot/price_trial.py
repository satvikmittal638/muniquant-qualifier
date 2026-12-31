"""Fit price-only challengers from the raw hourly tape with a purged label horizon."""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .research import OUT, candidates, frame, hold, source
from .screen import BARS, STARTS, headlines, mix, screen


def design(opens):
    # A decision at i sees open[i] == close[i-1], never high/low/close[i].
    x = pd.Series(opens, dtype=float)
    p = np.log(x) * 10000
    r = p.diff()
    sig = {w: r.rolling(w).std() for w in (12, 60, 240, 720)}
    vr = sig[60] / sig[240]
    f = {}
    for w in (1, 2, 3, 6, 480, 720, 960):
        f[f"mom{w}"] = p.diff(w)
        if w not in (1, 720):
            f[f"z{w}"] = p.diff(w) / ((sig[60] if w <= 6 else sig[240]) * np.sqrt(w))
    for w in (1, 2, 5):
        f[f"lag{w}"] = r.shift(w)
    f["efficiency"] = p.diff(6) / r.abs().rolling(6).sum()
    f["haar2"] = p.rolling(2).mean().diff(2)
    for w in (720, 1440):
        t = np.arange(w) - (w - 1) / 2
        f[f"slope{w}"] = np.r_[np.full(w - 1, np.nan), np.correlate(p, t / (t @ t), "valid")]
    f["donchian"] = (x - x.rolling(1200).min()) / (x.rolling(1200).max() - x.rolling(1200).min())
    f["dist"] = x / x.rolling(1440).mean() - 1
    for w, gate in [(480, vr < 1.2), (720, 1 / vr.clip(0.4, 4)), (1440, 1)]:
        f[f"sma{w}"] = (x - x.rolling(w).mean()) / x.rolling(w).std() * gate
    f["ulcer"] = np.sqrt(((x / x.rolling(480).max() - 1) ** 2).rolling(480).mean())
    f["vr"] = vr
    f["har_d"] = np.log(sig[12] / sig[240])
    f["har_w"] = np.log(sig[60] / sig[720])
    f["curve"] = np.log(sig[12] * sig[240] / sig[60] ** 2)
    f["asym"] = ((r**2) * np.sign(r)).rolling(480).sum() / (r**2).rolling(480).sum()
    for w in (240, 480):
        f[f"tail{w}"] = np.log(r.rolling(w).quantile(0.95) / -r.rolling(w).quantile(0.05))
    for name, v in [("abs", r.abs()), ("sign", np.sign(r))]:
        f[name] = v.rolling(240).corr(v.shift())
    for v, w in [(r, 60), (r, 240), (p, 120)]:
        a, b = v.shift(2), v.shift()
        code = (a > b) * 4 + (a > v) * 2 + (b > v) * 1
        probs = pd.concat([(code == i).rolling(w).mean() for i in (0, 1, 3, 4, 6, 7)], axis=1)
        f[f"ent{w}"] = -(probs * np.log(probs.clip(lower=1e-12))).sum(axis=1) / np.log(6)
    win = np.lib.stride_tricks.sliding_window_view(r.fillna(0).to_numpy(), 128)
    power = (
        abs(np.fft.rfft((win - win.mean(1, keepdims=True)) * np.hanning(128), axis=1)[:, 1:]) ** 2
    )
    ps = power / power.sum(1, keepdims=True).clip(min=1e-12)
    lo = ps[:, :10].sum(1)
    hi = ps[:, 32:].sum(1)
    for name, v in [
        ("low", lo),
        ("high", hi),
        ("ratio", np.log((lo + 1e-4) / (hi + 1e-4))),
        ("cent", ps @ np.arange(64)),
        ("fft_entropy", -(ps * np.log(ps.clip(min=1e-12))).sum(1)),
    ]:
        f[name] = np.r_[np.zeros(127), v]
    return pd.DataFrame(f).replace([np.inf, -np.inf], 0).fillna(0).to_numpy()


def fit_all(opens):
    X = design(opens)
    np.testing.assert_allclose(X[: STARTS[0]], design(opens[: STARTS[0]]), atol=1e-8)
    for algorithm, horizon in [("ridge", 12), ("ridge", 24), ("mlp", 12)]:
        y = 1e4 * np.log(opens[horizon:] / opens[:-horizon])
        targets = np.zeros(len(X), int)
        for start in STARTS:
            model = (
                Ridge(alpha=1000)
                if algorithm == "ridge"
                else MLPRegressor(hidden_layer_sizes=(16,), alpha=80, max_iter=80, random_state=42)
            )
            train = slice(2160, start - horizon)
            pipeline = make_pipeline(StandardScaler(), model)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                pipeline.fit(X[train], y[train])
            # Normalize with a full trailing window, seeded from this model's training period.
            pred = pd.Series(pipeline.predict(X[start - 1440 : start + BARS]))
            moments = pred.shift().rolling(1440)
            scores = ((pred - moments.mean()) / moments.std()).iloc[-BARS:].to_numpy()
            pos = 0
            for i in range(1, BARS):
                if abs(scores[i]) > 1:
                    pos = int(np.sign(scores[i]))
                elif pos * scores[i] < 0.3:
                    pos = 0
                targets[start + i] = pos
        yield f"{algorithm}{horizon}", targets


if __name__ == "__main__":
    h = source(True)
    base = candidates(h, frame(h))["staged"]
    news = dict(headlines(h))
    pair = np.clip(base + hold((news["MACRO_12"] + news["rare_production"])[::12], 1), -2, 2)
    assert np.array_equal(h.bars.open.values[1:], h.bars.close.values[:-1])
    prices = list(fit_all(h.bars.open.to_numpy()))
    plans = mix(base, prices)
    plans.update(
        {"news_" + k: v for k, v in mix(pair, prices).items() if k == "staged" or "_" in k}
    )
    df = screen(h, plans)
    df.to_csv(OUT / "refit.csv", index=False)
    print(df.iloc[:, :6].round(2).to_string(index=False))
