"""Development-only diagnostics. All event indices are trading-bar indices."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, norm, wasserstein_distance
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .common import BARS, write
from .features import label
from .inference import by_fdr


def study(history, seed=42):
    h, n = history.bars, history.news
    groups = n.groupby("tradable_from_bar")
    counts = groups.size().reindex(h.index, fill_value=0)
    signs = np.where(n.sentiment == "positive", 1, -1)
    signed = (
        n.assign(s=signs * n.strength)
        .groupby("tradable_from_bar")
        .s.sum()
        .reindex(h.index, fill_value=0)
    )
    bars = pd.DataFrame(
        dict(
            returns=label(h, 1),
            hour=h.index.hour,
            weekday=h.index.weekday,
            volume=h.volume_lots,
            spread=h.avg_spread_usd,
            news=counts,
            net=signed,
        ),
        index=h.index,
    )
    bars["abs_bp"] = abs(bars.returns)
    bars["risk"] = bars.returns.shift().rolling(60).std()
    bars["trend"] = h.open.pct_change(6) * 10000
    bars["recent_events"] = counts.shift().rolling(12).sum()
    ix = np.arange(len(h))
    last = np.maximum.accumulate(np.where(counts > 0, ix, -1))
    bars["since_event"] = np.where(last >= 0, ix - last, np.nan)
    bars["positive"] = groups.sentiment.apply(lambda v: (v == "positive").sum()).reindex(
        h.index, fill_value=0
    )
    bars["negative"] = counts - bars.positive
    bars["max_strength"] = groups.strength.max().reindex(h.index, fill_value=0)
    bars["strength"] = groups.strength.sum().reindex(h.index, fill_value=0)
    bars["conflict"] = (bars.positive > 0) & (bars.negative > 0)
    labels = {k: label(h, k) for k in (1, 2, 3, 6, 12, 24, 60)}
    masks = {}
    events = n.assign(bucket=np.floor(n.strength * 4).clip(upper=3).astype(int))
    for keys in (["category", "sentiment"], ["window", "sentiment"], ["bucket", "sentiment"]):
        for key, g in events.groupby(keys):
            masks[" / ".join(map(str, key))] = h.index.isin(g.tradable_from_bar)
    masks["No news"] = counts.values == 0
    masks["Mixed"] = groups.sentiment.nunique().reindex(h.index, fill_value=0).values == 2
    for hour in range(8, 20):
        masks[f"Hour {hour}"] = h.index.hour == hour
    for name, mask in {
        "Month start": h.index.is_month_start,
        "Month end": h.index.is_month_end,
        "Preceding trend positive": bars.trend.values > 0,
        "Preceding trend negative": bars.trend.values < 0,
    }.items():
        masks[name] = mask
    rows, curves = [], {}
    rng = np.random.default_rng(seed)
    # Resample contiguous weeks, preserving the event count in each sampled week.
    week = np.arange(len(h)) // 60
    blocks = int(week[-1]) + 1
    weights = rng.multinomial(blocks, np.full(blocks, 1 / blocks), size=250)
    offsets = np.arange(-3, 37)
    opens = np.r_[h.open.values, h.close.iloc[-1]]
    for name, mask in masks.items():
        ix = np.flatnonzero(mask)
        for k, y in labels.items():
            good = mask & np.isfinite(y)
            values = y[good]
            if len(values) < 2:
                continue
            sums = np.bincount(week[good], values, minlength=blocks)
            freq = np.bincount(week[good], minlength=blocks)
            se = np.std(sums - values.mean() * freq, ddof=1) * np.sqrt(blocks) / len(values)
            rows.append(
                dict(
                    group=name,
                    horizon=k,
                    count=len(values),
                    mean_bp=values.mean(),
                    se=se,
                    p=2 * norm.sf(abs(values.mean() / se)) if se else 1,
                )
            )
        valid = ix[(ix >= 3) & (ix + 36 <= len(h))]
        if len(valid) < 10:
            continue
        changes = (opens[valid[:, None] + offsets] / opens[valid, None] - 1) * 10000
        agg = np.zeros((blocks, len(offsets)))
        np.add.at(agg, week[valid], changes)
        count = np.bincount(week[valid], minlength=blocks)
        samples = (weights @ agg) / np.maximum(1, (weights @ count)[:, None])
        curves[name] = dict(
            n=len(valid), mean=changes.mean(0), bounds=np.quantile(samples, [0.025, 0.975], axis=0)
        )
    table = pd.DataFrame(rows)
    table["q_by"] = by_fdr(table.p.values)
    table["supported"] = table["count"] >= 30
    # Match events to bars with the same hour. For openings use a complement
    # within that hour whenever there are no headline-free observations.
    controls = []
    for name, mask in masks.items():
        for hour in np.unique(h.index.hour[mask]):
            clock = h.index.hour == hour
            outside = clock & ~mask
            quiet = outside & (counts.to_numpy() == 0)
            compare = quiet if quiet.sum() >= 20 else outside
            if compare.sum() < 20:
                continue
            for k in (1, 3, 12):
                y = labels[k]
                active = y[clock & mask & np.isfinite(y)]
                other = y[compare & np.isfinite(y)]
                if len(active) >= 10 and len(other):
                    controls.append(
                        dict(
                            group=name,
                            hour=int(hour),
                            horizon=k,
                            n=len(active),
                            control="quiet" if quiet.sum() >= 20 else "complement",
                            control_n=len(other),
                            delta_bp=active.mean() - other.mean(),
                        )
                    )
    return bars, table, curves, controls


def regime_filter(r, baseline):
    # Two fixed transition probabilities. Estimate emission scale only on the early prefix.
    sigma = np.maximum(1, np.std(baseline) * np.array([0.7, 1.6]))
    high = 0.5
    result = []
    for value in r:
        prior = 0.04 + 0.92 * high
        likelihood = np.exp(np.maximum(-600, -0.5 * (value / sigma) ** 2)) / sigma
        high = prior * likelihood[1] / (prior * likelihood[1] + (1 - prior) * likelihood[0])
        result.append(high)
    return result


def change_points(errors):
    """One-sided Page–Hinkley on absolute errors observed after each close."""
    total = low = mean = 0.0
    count = 0
    alarms = []
    for i, error in enumerate(errors):
        count += 1
        mean += (abs(error) - mean) / count
        total += abs(error) - mean - 0.5
        low = min(low, total)
        if count > 120 and total - low > 600:
            alarms.append(i)
            total = low = mean = 0.0
            count = 0
    return alarms


def drift(bars, full=False):
    cols = ["returns", "abs_bp", "volume", "news", "net", "trend", "risk"]
    x = bars[cols].dropna().to_numpy()
    width = min(BARS, len(x) // 3)
    old, recent = x[:-width], x[-width:]
    result = {}
    for name, a, b in zip(cols, old.T, recent.T, strict=True):
        edges = np.unique(np.quantile(a, np.linspace(0, 1, 11)))
        edges = np.r_[-np.inf, edges[1:-1], np.inf]
        left, right = [np.histogram(z, edges)[0] + 0.5 for z in (a, b)]
        left, right = left / left.sum(), right / right.sum()
        rho = np.corrcoef(a[:-1], a[1:])[0, 1] if a.std() else 0
        result[name] = dict(
            psi=np.sum((left - right) * np.log(left / right)),
            wasserstein=wasserstein_distance(a, b),
            residual_ks=ks_2samp(a[1:] - rho * a[:-1], b[1:] - rho * b[:-1]).statistic,
        )
    diagnostics = dict(features=result, flags=[c for c in cols if result[c]["psi"] >= 0.25])
    if full:
        data = np.vstack([old[-width:], recent])
        y = np.repeat([0, 1], width)
        probabilities = np.zeros(len(y))
        for block in np.array_split(np.arange(width), 4):
            test = np.r_[block, block + width]
            train = np.setdiff1d(np.arange(2 * width), test)
            classifier = GradientBoostingClassifier(n_estimators=30, max_depth=2, random_state=42)
            classifier.fit(data[train], y[train])
            probabilities[test] = classifier.predict_proba(data[test])[:, 1]
        diagnostics["auc"] = roc_auc_score(y, probabilities)
        if diagnostics["auc"] > 0.75:
            diagnostics["flags"].append("time classifier")
        filtered = np.array(regime_filter(x[:, 0], old[:, 0]))
        diagnostics["regime"] = filtered[-width:]
        diagnostics["transitions"] = np.flatnonzero(np.diff((filtered[-width:] > 0.5).astype(int)))
        forecast = np.std(old[:, 0]) * np.sqrt(0.7**2 * (1 - filtered) + 1.6**2 * filtered)
        observed = x[-width:, 0]
        pred = forecast[-width - 1 : -1]
        rolling = recent[:, -1]
        diagnostics["volatility_mse"] = dict(
            filtered=np.mean((abs(observed) - pred) ** 2),
            rolling=np.mean((abs(observed) - rolling) ** 2),
        )
        diagnostics["change_bars"] = change_points(abs(observed) - pred)
    return diagnostics


def scan(history, end, folder, seed, full=False):
    training = history.prefix(end)
    bars, table, curves, controls = study(training, seed)
    n = training.news
    cats = pd.crosstab(n.tradable_from_bar, n.category).clip(upper=1)
    day = bars.groupby(["weekday", "hour"]).returns.agg(["mean", "sem", "count"])
    hour = bars.groupby("hour")[["returns", "abs_bp", "news", "volume", "spread"]].mean()
    closes = training.bars.close
    # Diagnostic-only bins are fit on the development prefix. Never feed these to a rule.
    change = closes.diff()
    gains = change.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    losses = (-change.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    bars["rsi"] = (100 * gains / (gains + losses)).shift()
    bars["zscore"] = ((closes - closes.rolling(24).mean()) / closes.rolling(24).std()).shift()
    bars["rank"] = closes.rolling(60).rank(pct=True).shift()
    bars["efficiency"] = (closes.diff(12).abs() / change.abs().rolling(12).sum()).shift()
    bins = {}
    for feature in ("rsi", "trend", "zscore", "rank", "efficiency", "net", "risk", "volume"):
        feature_values = bars[feature].shift() if feature == "volume" else bars[feature]
        groups = pd.qcut(feature_values, 10, labels=False, duplicates="drop")
        by_bin = pd.DataFrame(
            {str(k): label(training.bars, k) for k in (1, 3, 6, 12, 24, 60)}, index=bars.index
        )
        bins[feature] = dict(
            means=by_bin.groupby(groups).mean().to_dict("list"),
            counts=by_bin.groupby(groups).count().to_dict("list"),
        )
    topic_counts = pd.crosstab(n.category, n.sentiment).reindex(
        columns=["positive", "negative"], fill_value=0
    )
    strength = pd.crosstab(n.category, np.minimum(9, np.floor(10 * n.strength))).reindex(
        columns=range(10), fill_value=0
    )
    rolling_vol = bars.returns.rolling(240).std().iloc[11::12]
    vol_group = pd.qcut(bars.risk, 3, labels=False, duplicates="drop")
    interactions = {}
    for topic in cats:
        present = cats[topic].reindex(bars.index, fill_value=0).astype(bool)
        interactions[topic] = (
            bars.returns[present].groupby(vol_group).mean().reindex(range(3)).tolist()
        )
    autocorr = {str(k): [bars.returns.autocorr(k), bars.abs_bp.autocorr(k)] for k in range(1, 61)}
    data = dict(
        end=str(bars.index[-1]),
        n=len(bars),
        hour=hour.to_dict("list"),
        calendar={c: day[c].unstack().values for c in day},
        topics=list(cats),
        topic_counts=topic_counts.to_dict("list"),
        strengths=strength.values,
        interaction=interactions,
        vol=rolling_vol.values,
        bins=bins,
        pairs=(cats.T @ cats).values,
        curves=curves,
        returns=bars.returns.values,
        acf=autocorr,
        drift=drift(bars, full),
        daily=closes.iloc[11::12].values,
        dates=closes.index[11::12].strftime("%Y-%m-%d").tolist(),
        sample=training.bars.tail(240)
        .join(bars.news)
        .reset_index()
        .astype({"timestamp": str, "bar_end": str})
        .to_dict("list"),
    )
    write(folder / "scan.json", data)
    write(folder / "hypotheses.csv", table.sort_values("q_by").to_csv(index=False))
    write(folder / "market_features.csv", bars.to_csv())
    write(folder / "event_controls.csv", pd.DataFrame(controls).to_csv(index=False))
    return data
