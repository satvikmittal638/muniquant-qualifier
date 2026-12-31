"""Offline test fixtures and reproducible construction-sample checks."""

from collections import Counter
from decimal import Decimal

import numpy as np
import pandas as pd

from .common import PRACTICE
from .data import History, load
from .features import build
from .sim import PaperExchange
from .strategies import RULES
from .strategy import columns, fit, scores, targets


def pilot(history, seed=42):
    h = history.bars.iloc[: 206 * 12]
    groups = {t: Counter() for t in h.index[::12]}
    for e in history.news.itertuples():
        if e.tradable_from_bar in groups:
            groups[e.tradable_from_bar][e.window] += Decimal(str(e.strength)) * (
                1 if e.sentiment == "positive" else -1
            )
    days = []

    def sign(x):
        return int(x > 0) - int(x < 0)

    for d in range(1, 206):
        rows = h.iloc[d * 12 : d * 12 + 12]
        batch = groups[rows.index[0]]
        a, b = batch["after_close"], batch["pre_open"]
        votes = [
            sign(a + b),
            sign(b) * (a * b > 0),
            sign(b) * (a * b < 0),
            sign(a) * (a * b < 0),
            sign(a + b) * (a * b < 0),
            sign(rows.close.iloc[0] - rows.open.iloc[0]),
        ]
        observations = []
        for j, vote in enumerate(votes):
            ratio = rows.close.iloc[11 if j == 5 else 2] / rows.open.iloc[11 if j == 5 else 0]
            gross = vote * 10000 * (ratio - 1)
            observations.append([gross, gross - 2.5 * (ratio + 1)] if vote else [np.nan, np.nan])
        days.append(observations)
    data = np.array(days)
    indices = (np.random.default_rng(seed).integers(0, 205, (5000, 41, 1)) + np.arange(5)) % 205
    net = data[:, :, 1]
    resample = indices.reshape(5000, 205)
    diff = np.nan_to_num(net[:, 1]) - net[:, 0]
    return dict(
        counts=np.isfinite(net).sum(0),
        means=np.nanmean(data, axis=0),
        bounds=np.percentile(np.nanmean(net[resample], axis=1), [2.5, 97.5], axis=0),
        paired=diff.mean(),
        paired_bounds=np.percentile(diff[resample].mean(1), [2.5, 97.5]),
        tied=groups[pd.Timestamp("2021-01-14 08:00")]["after_close"] == 0,
    )


def synthetic(seed=42, days=410, effect="news"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=days)
    t = dates.repeat(12) + pd.to_timedelta(np.tile(np.arange(8, 20), days), unit="h")
    y = rng.normal(0, np.where(np.arange(len(t)) % 360 < 180, 12, 24))
    stories = []
    for i, day in enumerate(dates):
        direction = rng.choice([-1, 1])
        size = 50 if effect in ("news", "flip") else 0
        if effect == "flip" and i >= days // 2:
            size *= -1
        y[i * 12] += direction * size
        if effect == "calendar":
            y[i * 12 + 11] += 60 * np.sign(y[i * 12])
        for hr, sign in ((-3, direction), (6, direction), (7, -direction)):
            published = day + pd.Timedelta(hours=hr)
            stories.append(
                dict(
                    news_id=str(len(stories)),
                    category="test",
                    timestamp=published,
                    tradable_from_bar=t[i * 12],
                    strength=0.1 if hr == 7 else 0.8,
                    window="after_close" if hr < 0 else "pre_open",
                    headline="synthetic",
                    sentiment="positive" if sign == 1 else "negative",
                    weekday=published.strftime("%a"),
                )
            )
    close = 2000 * np.cumprod(1 + y / 10000)
    bars = pd.DataFrame(
        dict(
            bar_end=t + pd.Timedelta(hours=1),
            weekday=t.strftime("%a"),
            open=np.r_[2000, close[:-1]],
            close=close,
            volume_lots=rng.integers(1, 90, len(t)),
            avg_spread_usd=1,
        ),
        index=t,
    )
    bars.index.name = "timestamp"
    bars["high"] = np.maximum(bars.open, bars.close)
    bars["low"] = np.minimum(bars.open, bars.close)
    return History(bars, pd.DataFrame(stories), {})


def prefix_test():
    h = synthetic(days=170)
    original = build(h)
    cuts = (1464, 1581, len(h.bars) - 1)
    for cut in cuts:
        mutated = synthetic(days=170)
        cut_ts = mutated.bars.index[cut]
        mutated.bars.loc[cut_ts:, "close"] *= 1.17
        mutated.bars.loc[cut_ts:, "volume_lots"] += 100
        mutated.news.loc[mutated.news.tradable_from_bar >= cut_ts, "strength"] = 0.393
        # Add pending and mixed future headlines whose publication preceded the cutoff.
        if cut >= 1:
            prev_ts = mutated.bars.index[cut - 1]
            extra = pd.DataFrame(
                [
                    dict(
                        news_id="extra-pending-1",
                        category="test",
                        timestamp=prev_ts + pd.Timedelta(minutes=15),
                        tradable_from_bar=cut_ts,
                        strength=0.9,
                        window="after_close" if prev_ts.hour >= 19 else "intraday",
                        headline="pending",
                        sentiment="positive",
                        weekday=prev_ts.strftime("%a"),
                    ),
                    dict(
                        news_id="extra-mixed-2",
                        category="test",
                        timestamp=prev_ts + pd.Timedelta(minutes=30),
                        tradable_from_bar=cut_ts,
                        strength=0.7,
                        window="pre_open" if cut_ts.hour == 8 else "intraday",
                        headline="conflict",
                        sentiment="negative",
                        weekday=prev_ts.strftime("%a"),
                    ),
                ]
            )
            mutated = History(
                mutated.bars, pd.concat([mutated.news, extra], ignore_index=True), {}
            )
        changed = build(mutated)
        truncated = build(mutated.prefix(cut))
        extra_cols = [c for c in changed.columns if c not in original.columns]
        if extra_cols:
            assert not changed.iloc[:cut][extra_cols].any().any()
        pd.testing.assert_frame_equal(
            original.iloc[:cut], changed.iloc[:cut][original.columns], check_exact=True
        )
        pd.testing.assert_frame_equal(original.iloc[:cut], truncated, check_exact=True)
        left = fit(original.iloc[:1200], h.bars.iloc[:1200])
        right = fit(changed.iloc[:1200], mutated.bars.iloc[:1200])
        assert left == right
        a, b = scores(columns(original), left), scores(columns(changed), right)
        for name in RULES:
            np.testing.assert_array_equal(
                targets(name, a[name])[:cut], targets(name, b[name])[:cut]
            )
        # A sentinel using the next close must fail the identical-prefix test.
        assert h.bars.close.shift(-1).iloc[cut - 1] != mutated.bars.close.shift(-1).iloc[cut - 1]


def selftest(seed):
    from .inference import uncertainty
    from .metrics import sharpe

    prefix_test()
    result = pilot(load(PRACTICE))
    np.testing.assert_array_equal(result["counts"], [205, 116, 88, 88, 88, 195])
    np.testing.assert_allclose(
        result["means"][:, 1], [-2.87, 3.36, -2.16, -7.83, -10.85, -3.54], atol=0.005
    )
    assert result["tied"]
    worlds = []
    for effect in ("news", "calendar", "flip", "null"):
        for j in range(3):
            h = synthetic(seed + j, effect=effect)
            x = build(h)
            name = "C1" if effect == "calendar" else "N1"
            model = fit(x.iloc[:1440], h.bars.iloc[:1440], False)
            sig = scores(columns(x), model)[name]
            stats = []
            for lo, hi in ((1440, 2460), (2460, len(x))):
                bars = h.bars.iloc[lo:hi]
                path = PaperExchange().run(
                    bars.open.values, bars.close.values, targets(name, sig[lo:hi])
                )
                stats.append(
                    dict(sr=sharpe(path.returns), dsr=uncertainty(path.returns, 4, 0.02)["dsr"])
                )
            worlds.append(
                dict(
                    effect=effect,
                    seed=seed + j,
                    segments=stats,
                    retained=all(t["dsr"] >= 0.95 for t in stats),
                )
            )
    return dict(
        prefix=True,
        pilot=result,
        worlds=worlds,
        rates={
            k: np.mean([w["retained"] for w in worlds if w["effect"] == k])
            for k in ("news", "calendar", "flip", "null")
        },
    )
