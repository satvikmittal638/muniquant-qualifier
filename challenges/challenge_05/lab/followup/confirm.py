"""Challenge 5 only. Compare reversal selection with matched random restrictions."""

import numpy as np
import pandas as pd

from harness.common import write
from harness.sim import PaperExchange

from ..extensions.paths import fast, inputs
from ..extensions.search import STARTS, candidates, context
from .manage import features, variant_paths
from .prelaunch import OUT


def sr(r):
    return np.sqrt(3024) * r.mean(axis=-1) / r.std(axis=-1, ddof=1)


def events(p):
    pos = p["fade"]
    ids = np.full(len(pos), -1)
    starts = []
    for i in np.flatnonzero(pos):
        if ids[i] < 0:
            ids[i : i + 60] = len(starts)
            starts.append(i)

    def plan(keep):
        lookup = np.pad(np.atleast_2d(keep), ((0, 0), (0, 1)))
        z = np.where(lookup[:, ids], pos, p["quiet50"])
        return np.where(p["inventory"] != 0, 4 * p["inventory"], z)

    return np.array(starts, dtype=int), plan


def placebo(rng, n, side, keep, plan, o, c):
    # Condition on both the number and direction of reversals in each replay.
    masks = np.zeros((n, len(side)), bool)
    for sign in (-1, 1):
        cols = side == sign
        masks[:, cols] = rng.random((n, cols.sum())).argsort(1).argsort(1) < keep[cols].sum()
    stats = []
    for part in np.array_split(masks, n // 100):
        q = plan(part)
        dq = np.diff(q, prepend=0, axis=1)
        assert abs(dq).max() <= 5
        pnl = 25 * ((c - o) * q - o * 0.00025 * abs(dq))
        eq = 1e6 + pnl.cumsum(axis=1) - pnl
        assert np.all(abs(q) * 25 * o * 1.00025 <= eq)
        r = pnl / eq
        stats.append(np.stack([r.sum(1), (r * r).sum(1), pnl.sum(1)]))
    return np.hstack(stats)


def main():
    rng = np.random.default_rng(10286)
    x = inputs()
    ctx = context(x)
    f = features(x)
    z = x.n
    assert set(z.sentiment) == {"positive", "negative"}
    signed = z.strength.where(z.sentiment == "positive", -z.strength)
    h = signed.groupby(z.tradable_from_bar).sum().reindex(x.b.index, fill_value=0)
    signals = {}
    for width in [36, 48, 60, 72, 84]:
        u = h.rolling(width).sum()
        for center in [0, 600, 1200, 2400]:
            v = u - u.rolling(center).mean().shift(1) if center else u
            for lag in [0, 1, 3, 12]:
                signals[width, center, lag] = v.shift(lag).values
    np.testing.assert_allclose(signals[60, 1200, 0], f["all"], atol=1e-10)
    draws = 10000
    pooled = np.zeros((3, draws))
    ledger = []
    sensitivity = []
    pairs = []
    early = []
    stresses = []
    for d in range(206, 1397, 170):
        s = d * 12
        paths = variant_paths(x, ctx, f, d)
        if d not in STARTS:
            early.append(
                dict(
                    start=d,
                    **{
                        key: sr(fast(x, s, paths[key])[0])
                        for key in ["armed", "against_all", "with_all"]
                    },
                )
            )
            continue
        p = candidates(ctx, s, s + 2040)
        o = x.price[s : s + 2040]
        c = x.b.close.values[s : s + 2040]
        idx, plan = events(p)
        k = idx + s
        side = p["fade"][idx]
        keep = side * f["all"].values[k] <= 0
        np.testing.assert_array_equal(plan(np.ones_like(keep))[0], paths["armed"])
        np.testing.assert_array_equal(plan(keep)[0], paths["against_all"])
        pair = []
        for name in ["armed", "against_all"]:
            q = paths[name]
            r, trades, _, fees = fast(x, s, q)
            paper = PaperExchange().run(o, c, q)
            assert paper.rejected == 0 and paper.trades == trades.sum()
            np.testing.assert_allclose(paper.returns, r, atol=1e-12)
            np.testing.assert_allclose(paper.fees, fees.sum(), atol=1e-6)
            pair.append(r)
            for cost, lag in [(2.5, 0), (5, 0), (2.5, 1), (5, 1)]:
                a, b, g, _ = fast(x, s, q, cost, lag)
                stresses.append(
                    dict(
                        start=d,
                        name=name,
                        fee=cost,
                        lag=lag,
                        sharpe=sr(a),
                        trades=b.sum(),
                        net=g.sum(),
                    )
                )
        pairs.append(pair)
        pooled += placebo(rng, draws, side, keep, plan, o, c)
        for i, j in enumerate(idx):
            end = min(j + 60, 2040)
            ledger.append(
                dict(
                    start=d,
                    time=x.b.index[s + j],
                    hours=end - j,
                    side=side[i],
                    move_bp=1e4 * (o[j] / x.price[s + j - 60] - 1),
                    news=f["all"].iat[s + j],
                    kept=keep[i],
                    gross_reversal_bp=1e4 * side[i] * (c[end - 1] / o[j] - 1),
                )
            )
        for (width, center, lag), sig in signals.items():
            mask = side * sig[k] <= 0
            r = fast(x, s, plan(mask)[0])[0]
            sensitivity.append(
                dict(
                    start=d,
                    width=width,
                    center=center,
                    lag=lag,
                    kept=mask.sum(),
                    sharpe=sr(r),
                    diff=sr(r) - sr(pair[0]),
                )
            )
    for name, data in [
        ("early", early),
        ("events", ledger),
        ("sensitivity", sensitivity),
        ("stress", stresses),
    ]:
        pd.DataFrame(data).to_csv(OUT / ("confirm_" + name + ".csv"), index=False)
    sums, squares, net = pooled
    n = 3 * 2040
    random_sr = np.sqrt(3024) * sums / n / np.sqrt((squares - sums**2 / n) / (n - 1))
    pd.DataFrame(dict(sharpe=random_sr, net=net)).to_csv(OUT / "placebo.csv", index=False)
    a = np.array(pairs).transpose(1, 0, 2)
    observed = sr(a.reshape(2, -1))
    # Paired nonoverlapping ten-day blocks, sampled within each window.
    blocks = a.reshape(2, 3, 17, 120)
    totals = blocks.sum(-1)
    ss = (blocks**2).sum(-1)
    weights = rng.multinomial(17, np.ones(17) / 17, size=(draws, 3))
    m = np.einsum("ijk,ljk->il", weights, totals)
    sq = np.einsum("ijk,ljk->il", weights, ss)
    boot = np.sqrt(3024) * m / n / np.sqrt((sq - m * m / n) / (n - 1))
    delta = boot[:, 1] - boot[:, 0]
    summary = dict(
        armed=observed[0],
        candidate=observed[1],
        gain=observed[1] - observed[0],
        paired_interval=np.quantile(delta, [0.025, 0.975]).tolist(),
        matched_at_least_as_good=(1 + sum(random_sr >= observed[1])) / (draws + 1),
        matched_median=np.median(random_sr),
        draws=draws,
    )
    write(OUT / "confirm.json", summary)
    print(summary)
    print(
        pd.DataFrame(ledger)
        .groupby(["start", "kept"])
        .gross_reversal_bp.agg(["size", "mean", "median"])
    )
    print(pd.DataFrame(early))
    print(pd.DataFrame(stresses).round(3).to_string(index=False))
    g = pd.DataFrame(sensitivity).groupby(["width", "center", "lag"])["diff"].min()
    print("Improved all windows", g.gt(0).groupby("center").sum())


if __name__ == "__main__":
    main()
