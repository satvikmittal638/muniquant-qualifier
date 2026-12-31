"""All trials are retrospective, with warm indicators and flat initial positions."""

import numpy as np
import pandas as pd

from .audit import OUT
from .paths import fade, fast, inputs, metrics, pulse, schedule

STARTS = [1056, 1226, 1396]


def context(x):
    p = pd.Series(x.price)
    # Normalize quite different news vs price timescales before combining.
    r = p.pct_change(60)
    shock = pulse(x)
    slow = pulse(x, 72)
    quick = pulse(x, 48)
    high = p.rolling(61).max()
    low = p.rolling(61).min()
    dd = p / high - 1
    up = p / low - 1
    excursion = np.where(dd < -0.05, 1, np.where(up > 0.05, -1, 0))
    previous = pd.Series(shock).replace(0, np.nan).ffill(limit=12).fillna(0)
    turn = previous * (np.sign(p.diff(3)) == previous)
    efficient = r.abs() / p.pct_change().abs().rolling(60).sum()
    three = quick + shock + slow
    triggers = {
        "fade": shock,
        "two_clocks": np.where(abs(three) >= 2, np.sign(three), 0),
        "from_extreme": excursion,
        "turned": turn.to_numpy(),
        "direct": shock * (efficient > 0.24).to_numpy(),
        "choppy": shock * (efficient <= 0.24).to_numpy(),
        "fade4": pulse(x, 60, 0.04),
        "fade6": pulse(x, 60, 0.06),
    }
    h = x.day
    inv = x.inv
    score = h.score.to_numpy()
    flt = x.mh
    news = {
        "inventory": inv,
        "mh": schedule(flt, 12),
        "liquid": schedule(flt * h.liquid, 12),
        "strict": schedule(flt * (abs(score) == 2), 12),
        "mh_open": schedule(flt),
        "all_week": schedule(np.sign(score), 12),
    }
    for cut in [40, 45, 50]:
        news["quiet" + str(cut)] = schedule(flt * (x.vol <= cut), 12)
    news["quiet_open"] = schedule(flt * (x.vol <= 45))
    news["noisy_open"] = schedule(flt * (x.vol > 45))
    news["strict_open"] = schedule(flt * (abs(score) == 2))
    news["mh_short"] = schedule(flt, 3)
    news["mh_late"] = news["mh"] - news["mh_open"]
    news["inv_missing"] = schedule(
        h.score.ne(0) * np.sign(h.score) * (np.sign(h.score) == np.sign(x.w.INVE - 400))
    )
    news["inv_confirm"] = inv * (np.sign(inv) == np.sign(news["mh_open"]))
    news["inv_veto"] = inv * (inv * news["mh_open"] >= 0)
    news["inv_relaxed"] = schedule(np.sign(x.w.INVE - 400) * (abs(x.w.INVE - 400) >= 900))
    news["inv_quiet"] = inv * schedule(x.vol <= 45)
    return triggers, news


def combine(inv, base, size=4):
    # A one-lot background position may be replaced by a four-lot opening trade.
    return np.where(inv != 0, size * inv, base)


def candidates(ctx, lo, hi):
    triggers, news = ctx
    trial = {k: fade(v, lo, hi) for k, v in triggers.items()}
    trial.update({k: q[lo:hi].copy() for k, q in news.items()})
    for k in news:
        trial[k][0] = 0
    z = trial["fade"]
    inv = trial["inventory"]
    for k in ["mh", "liquid", "quiet40", "quiet45", "quiet50", "strict", "mh_open", "all_week"]:
        trial["blend_" + k] = z + trial[k]
    for k in triggers:
        trial["inv_" + k] = combine(inv, trial[k])
    for k in ["mh", "liquid", "quiet40", "quiet45", "quiet50", "strict", "mh_open"]:
        trial["inv_" + k] = combine(inv, trial[k])
        base = z + trial[k]
        trial["three_" + k] = combine(inv, base, 3)
        trial["prefer_" + k] = combine(inv, np.where(z != 0, z, trial[k]))
    for size in (1, 2, 3):
        trial["size_" + str(size)] = combine(inv, z, size)
    trial["inv_first"] = combine(inv, np.where(z != 0, z, trial["mh_open"]))
    trial["inv_relaxed_fade"] = combine(trial["inv_relaxed"], z)
    return trial


def evaluate(x, ctx, starts, names=None, stress=False):
    rows = []
    for d in starts:
        lo = d * 12
        trials = candidates(ctx, lo, lo + 2040)
        for k, q in trials.items():
            if names and k not in names:
                continue
            for fee, delay in [(2.5, 0), (5, 0), (2.5, 1)] if stress else [(2.5, 0)]:
                r = fast(x, lo, q, fee, delay)
                rows.append(
                    dict(day=d, date=x.day.index[d], name=k, fee=fee, delay=delay, **metrics(*r))
                )
    return pd.DataFrame(rows)


def main():
    x = inputs()
    ctx = context(x)
    df = evaluate(x, ctx, range(36, 1397, 170), stress=True)
    df.to_csv(OUT / "candidates.csv", index=False)
    recent = df[(df.day >= 1056) & (df.fee == 2.5) & (df.delay == 0)]
    t = recent.pivot(index="name", columns="day", values="sharpe")
    t["min_trades"] = recent.groupby("name").trades.min()
    t["min"] = t[STARTS].min(axis=1)
    t["mean"] = t[STARTS].mean(axis=1)
    t["late"] = df[(df.day >= 1056) & (df.delay == 1)].groupby("name").sharpe.mean()
    t["fees"] = df[(df.day >= 1056) & (df.fee == 5)].groupby("name").sharpe.mean()
    t.sort_values("mean", ascending=False).to_csv(OUT / "ranking.csv")
    print(t.sort_values("mean", ascending=False).round(2).to_string())
    rolling = evaluate(
        x,
        ctx,
        range(x.start // 12, 1397),
        [
            "inventory",
            "fade",
            "mh",
            "liquid",
            "strict",
            "blend_mh",
            "blend_liquid",
            "blend_quiet45",
            "inv_fade",
            "inv_turned",
            "three_quiet45",
            "prefer_mh",
            "prefer_quiet50",
            "prefer_quiet45",
            "inv_strict",
            "inv_two_clocks",
            "inv_relaxed_fade",
            "three_liquid",
            "inv_first",
            "prefer_liquid",
            "inv_mh_open",
        ],
    )
    rolling.to_csv(OUT / "rolling.csv", index=False)
    print(
        rolling.groupby("name")
        .agg(
            low=("sharpe", "min"),
            median=("sharpe", "median"),
            win=("sharpe", lambda s: (s > 0).mean()),
            min_n=("trades", "min"),
            avg_n=("trades", "mean"),
            penalty=("trades", lambda t: (t < 8).mean()),
        )
        .round(3)
    )


if __name__ == "__main__":
    main()
