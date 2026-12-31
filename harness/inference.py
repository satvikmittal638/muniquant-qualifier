"""Inference on aligned, net, walk-forward hourly returns. Units stay hourly until display."""

import math
from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import norm, rankdata

from .metrics import ANNUAL, sharpe


def by_fdr(p):
    p = np.asarray(p)
    n = len(p)
    order = np.argsort(p)
    rank = np.arange(1, n + 1)
    adj = p[order] * n * np.sum(1 / rank) / rank
    return np.minimum(1, np.minimum.accumulate(adj[::-1])[::-1])[np.argsort(order)]


def hac_variance(x, lag=None):
    """Bartlett-kernel long-run variance of an influence series."""
    x = np.asarray(x) - np.mean(x)
    n = len(x)
    lag = lag or max(1, int(4 * (n / 100) ** (2 / 9)))
    var = x @ x
    for j in range(1, min(n, lag + 1)):
        var += 2 * (1 - j / (lag + 1)) * (x[j:] @ x[:-j])
    return max(var / n, 1e-30)


def effective_trials(panel):
    paths = np.unique(panel.T, axis=0)
    paths = paths[paths.std(1) > 0]
    if len(paths) < 2:
        return dict(distinct=len(paths), clusters=len(paths), rank=float(len(paths)))
    corr = np.clip(np.corrcoef(paths), -1, 1)
    distance = squareform(1 - abs(corr), checks=False)
    labels = fcluster(linkage(distance, method="average"), 0.3, criterion="distance")
    eig = np.maximum(0, np.linalg.eigvalsh(corr))
    return dict(distinct=len(paths), clusters=len(set(labels)), rank=eig.sum() ** 2 / (eig @ eig))


def uncertainty(x, trials, dispersion):
    if len(x) < 3 or not x.std():
        return {}
    sr = x.mean() / x.std(ddof=1)
    z = (x - x.mean()) / x.std()
    influence = z - 0.5 * sr * (z * z - 1)
    long_var = hac_variance(influence)
    iid = max(1e-15, 1 - np.mean(z**3) * sr + (0.25 * sr**2) * (np.mean(z**4) - 1))
    effective_n = min(len(x), len(x) * iid / long_var)
    k = max(1, trials)
    benchmark = (
        0
        if k <= 1
        else dispersion
        * (
            (1 - np.euler_gamma) * norm.ppf(1 - 1 / k)
            + np.euler_gamma * norm.ppf(1 - 1 / (math.e * k))
        )
    )
    gap = sr - benchmark
    return dict(
        dsr=norm.cdf(gap * np.sqrt(max(0, effective_n - 1) / iid)),
        min_hours=1 + iid * (norm.ppf(0.95) / gap) ** 2 if gap > 0 else None,
        effective_n=effective_n,
        benchmark_sr=benchmark * ANNUAL,
        hac_se=ANNUAL * np.sqrt(long_var / len(x)),
    )


def partitions(panel, purge=60, embargo=0.01):
    """Symmetric PBO and purged combinatorial selection on frozen OOS strategy columns."""
    n, k = panel.shape
    if k < 2 or n < 1200:
        return {}
    groups = np.array_split(np.arange(n), 8)

    def ranking(x):
        return x.mean(0) / np.maximum(x.std(0), 1e-15)

    ranks, results = [], []
    for split in combinations(range(8), 4):
        test = np.concatenate([groups[i] for i in split])
        train = np.ones(n, bool)
        train[test] = False
        winner = np.argmax(ranking(panel[train]))
        ranks.append(rankdata(ranking(panel[test]))[winner] / (k + 1))
    for split in combinations(range(8), 2):
        train = np.ones(n, bool)
        test = np.concatenate([groups[i] for i in split])
        for j in split:
            g = groups[j]
            train[max(0, g[0] - purge) : g[-1] + 1 + purge + math.ceil(n * embargo)] = False
        winner = np.argmax(ranking(panel[train]))
        results.append(sharpe(panel[test, winner]))
    return dict(
        pbo=float(np.mean(np.array(ranks) <= 0.5)),
        splits=len(ranks),
        cpcv_sharpes=results,
        purge=purge,
        embargo=embargo,
    )


def paired(panel, days, draws, seed):
    """Paired bootstrap Sharpe differences to last column, all hourly moments retained."""
    length = 12 * days
    rng = np.random.default_rng(seed)
    n = len(panel) // length
    blocks = panel[: n * length].reshape(n, length, -1)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    mean = weights @ blocks.mean(1) / n
    second = weights @ (blocks**2).mean(1) / n
    variance = (second - mean**2) * n * length / (n * length - 1)
    boot = np.divide(
        ANNUAL * mean,
        np.sqrt(np.maximum(0, variance)),
        out=np.full_like(mean, np.nan),
        where=variance > 1e-14 * second,
    )
    diff = boot[:, :-1] - boot[:, [-1]]
    estimate = np.array([sharpe(x) for x in panel.T])
    delta = estimate[:-1] - estimate[-1]
    # A draw with no trades has undefined Sharpe. Never turn a flat path into
    # an apparently precise zero-Sharpe comparator.
    valid = np.isfinite(diff).sum(axis=0)
    active = (valid >= 2) & np.isfinite(delta)
    pointwise = np.full((len(delta), 2), np.nan)
    simultaneous = np.full_like(pointwise, np.nan)
    for j in np.flatnonzero(active):
        sample = diff[:, j]
        pointwise[j] = np.quantile(sample[np.isfinite(sample)], [0.025, 0.975])
    complete = diff[:, active]
    complete = complete[np.isfinite(complete).all(axis=1)]
    if active.any() and len(complete) >= 2:
        se = np.maximum(1e-12, complete.std(0))
        critical = np.quantile(np.max(abs(complete - delta[active]) / se, axis=1), 0.95)
        simultaneous[active] = delta[active, None] + critical * se[:, None] * np.array([-1, 1])
    return dict(
        draws=draws,
        valid_draws=valid,
        simultaneous_draws=len(complete) if active.any() else 0,
        pointwise=pointwise,
        simultaneous=simultaneous,
    )


def multiple_tests(difference, draws, seed):
    """Stationary bootstrap of daily excess returns with fixed HAC studentisation."""
    daily = difference.reshape(-1, 12, difference.shape[1]).sum(1)
    n = len(daily)
    means = daily.mean(0)
    se = np.sqrt(np.array([hac_variance(x) for x in daily.T]) / n)
    observed = means / se
    rng = np.random.default_rng(seed)
    b = max(2, round(n ** (1 / 3)))
    # Random restarts of a circular walk. Reuse indices across all candidates.
    idx = np.arange(n)
    starts = rng.random((draws, n)) < 1 / b
    starts[:, 0] = True
    origin = np.maximum.accumulate(starts * idx, axis=1)
    new = rng.integers(0, n, size=origin.shape)
    sample = (np.take_along_axis(new, origin, axis=1) + idx - origin) % n
    boot = np.stack([daily[ix].mean(0) for ix in sample])
    t = (boot - means) / se
    order = np.argsort(-observed)
    peaks = np.maximum.accumulate(t[:, order[::-1]], axis=1)[:, ::-1]
    adjusted = (1 + (peaks >= observed[order]).sum(0)) / (draws + 1)
    stepdown = np.maximum.accumulate(adjusted)[np.argsort(order)]
    # Hansen consistent recentering retains the negative means of poor alternatives.
    offset = np.where(observed < -np.sqrt(2 * np.log(np.log(n))), observed, 0)
    spa = (1 + np.sum(np.maximum(0, (t + offset).max(1)) >= max(0, observed.max()))) / (draws + 1)
    return dict(stepdown=stepdown, spa=spa, block_days=b, draws=draws)


def analyse_panel(panel, benchmark, full, seed, draws, trials):
    eff = effective_trials(panel)
    deviation = np.std(panel.mean(0) / np.maximum(panel.std(0, ddof=1), 1e-15))
    diff = panel - benchmark[:, None]
    result = dict(effective=eff, raw_trials=trials, diagnostics=[], bootstrap={})
    for x in panel.T:
        stats = uncertainty(x, eff["clusters"], deviation)
        stats["dsr_raw"] = uncertainty(x, trials, deviation).get("dsr")
        result["diagnostics"].append(stats)
    for days in (5, 10):
        result["bootstrap"][str(days)] = paired(
            np.column_stack((panel, benchmark)), days, draws, seed + days
        )
    result["by"] = by_fdr([norm.sf(x.mean() * np.sqrt(len(x) / hac_variance(x))) for x in diff.T])
    if full:
        result["overfit"] = partitions(panel)
        result["multiple"] = multiple_tests(diff, draws, seed)
    return result
