"""Robustness measurements on Challenge 5 only. Retrospective, no new test set."""

import numpy as np
import pandas as pd

from .audit import OUT
from .paths import fade, fast, inputs, metrics, pulse, schedule
from .search import STARTS, candidates, combine, context


def stress(x, ctx):
    scores = []
    for j in STARTS:
        st = j * 12
        end = st + 2040
        news = schedule(x.mh, 12)[st:end].copy()
        news[0] = 0
        for look in [48, 60, 72]:
            for cut in [0.04, 0.05, 0.06]:
                raw = pulse(x, look, cut)
                for hold in [48, 60, 72]:
                    pos = fade(raw, st, end, hold)
                    base = np.where(pos != 0, pos, news)
                    for size in [2, 3, 4]:
                        inv = x.inv[st:end].copy()
                        inv[0] = 0
                        q = combine(inv, base, size)
                        m = metrics(*fast(x, st, q))
                        scores.append(dict(day=j, look=look, cut=cut, hold=hold, size=size, **m))
    df = pd.DataFrame(scores)
    df.to_csv(OUT / "neighbors.csv", index=False)
    print(df.groupby(["day", "size"]).sharpe.agg(["min", "median", "max"]).round(2))
    periods = []
    for j in STARTS:
        st = j * 12
        m = candidates(ctx, st, st + 2040)
        for k in [
            "inventory",
            "fade",
            "mh",
            "blend_liquid",
            "prefer_mh",
            "prefer_quiet50",
            "prefer_quiet45",
            "prefer_liquid",
            "inv_fade",
            "inv_relaxed_fade",
            "three_liquid",
        ]:
            q = m[k]
            base = fast(x, st, q)
            for label, arr in [
                ("base", base),
                ("higher_fee", fast(x, st, q, 5)),
                ("delay", fast(x, st, q, 2.5, 1)),
                ("stress", fast(x, st, q, 5, 1)),
            ]:
                periods.append(dict(day=j, name=k, case=label, **metrics(*arr)))
    pd.DataFrame(periods).to_csv(OUT / "stress.csv", index=False)


def paired(x, ctx):
    names = [
        "inventory",
        "fade",
        "blend_mh",
        "blend_liquid",
        "inv_fade",
        "prefer_mh",
        "prefer_quiet50",
        "prefer_quiet45",
        "prefer_liquid",
        "inv_relaxed_fade",
        "three_liquid",
    ]
    paths = {k: [] for k in names}
    for day in STARTS:
        m = candidates(ctx, day * 12, day * 12 + 2040)
        for k in names:
            paths[k].append(fast(x, day * 12, m[k])[0])
    r = np.array([np.concatenate(paths[k]) for k in names])

    def sr(v):
        return np.sqrt(3024) * np.mean(v, axis=-1) / np.std(v, axis=-1, ddof=1)

    actual = sr(r)
    rows = []
    for size in [5, 10, 17, 34]:
        # Resample the same block indices for every rule and retain the window mix.
        rng = np.random.default_rng(49)
        count = 170 // size
        w = rng.multinomial(count, np.full(count, 1 / count), size=(10000, 3)).reshape(10000, -1)
        v = r.reshape(len(names), -1, 12 * size)
        sums = w @ v.sum(-1).T
        squares = w @ (v * v).sum(-1).T
        n = r.shape[1]
        draws = (
            np.sqrt(3024) * sums / n / np.sqrt(np.maximum((squares - sums**2 / n) / (n - 1), 1e-16))
        )
        for j, k in enumerate(names):
            for baseline in ["inventory", "blend_liquid", "inv_fade", "prefer_mh"]:
                i = names.index(baseline)
                diff = draws[:, j] - draws[:, i]
                rows.append(
                    dict(
                        days=size,
                        name=k,
                        base=baseline,
                        sharpe=actual[j],
                        change=actual[j] - actual[i],
                        lo=np.quantile(diff, 0.025),
                        hi=np.quantile(diff, 0.975),
                        fraction_positive=(diff > 0).mean(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "paired.csv", index=False)
    print(df[(df.days == 10) & (df.name == "prefer_mh")].round(3).to_string(index=False))


def dropdays(x, ctx):
    rng = np.random.default_rng(381)
    rows = []
    for day in STARTS:
        s = day * 12
        p = candidates(ctx, s, s + 2040)
        for prob in (0.05, 0.10, 0.25):
            missed = rng.random((1500, 2040)) < prob
            idx = np.maximum.accumulate(np.where(missed, 0, np.arange(2040)), axis=1)
            for k in ["inventory", "blend_liquid", "prefer_mh", "prefer_quiet50"]:
                q = p[k][idx]
                o = x.price[s : s + 2040]
                c = x.b.close.values[s : s + 2040]
                delta = np.diff(q, axis=1, prepend=0)
                assert abs(delta).max() <= 5
                pnl = 25 * (q * (c - o) - abs(delta) * o * 0.00025)
                r = pnl / (1e6 + pnl.cumsum(1) - pnl)
                sr = np.sqrt(3024) * r.mean(1) / r.std(1, ddof=1)
                tr = np.sum((q[:, :-1] != 0) & (q[:, :-1] * q[:, 1:] <= 0), 1) + (q[:, -1] != 0)
                rows.append(
                    dict(
                        day=day,
                        name=k,
                        prob=prob,
                        median=np.median(sr),
                        q05=np.quantile(sr, 0.05),
                        below8=(tr < 8).mean(),
                        negative=(sr < 0).mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "missed.csv", index=False)


def main():
    x = inputs()
    ctx = context(x)
    stress(x, ctx)
    paired(x, ctx)
    dropdays(x, ctx)


if __name__ == "__main__":
    main()
