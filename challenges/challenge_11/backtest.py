"""Replay challenge 11 through the bot's live decision function. Standard library only."""
import csv
import math
import statistics
from collections import defaultdict

from my_bot import BARS, COST, HERE, LOT_T, MAX_LOTS, Strategy

START = 1_000_000.0


def read(filename):
    with (HERE / filename).open(newline="") as f:
        return list(csv.DictReader(f))


def history():
    bars = read("prices_hourly.csv")
    news = defaultdict(list)
    for item in read("news.csv"):
        news[item["tradable_from_bar"]].append(item)
    assert len(bars) == 1566 * BARS
    assert all(a["close"] == b["open"] for a, b in zip(bars, bars[1:]))
    return bars, news


def replay(bars, news, start, stop, fee=COST, delay=0):
    """start and stop are day offsets. Execute changes at the close of the triggering tick."""
    lo, hi = start * BARS, stop * BARS
    strategy = Strategy()
    warm = max(0, lo - 60 * BARS)
    strategy.previous = float(bars[warm]["open"])
    for row in bars[warm:lo]:
        strategy.close_bar(float(row["close"]), row["timestamp"].endswith("19:00"))
    strategy.ingest(news.get(bars[lo]["timestamp"]))
    pos = 0
    equity = peak = START
    worst = fees = 0.0
    hourly, trades = [], []
    invested = 0
    pending = {}
    for i in range(lo, hi):
        row = bars[i]
        old = equity
        mid = float(row["close"])
        equity += LOT_T * pos * (mid - float(row["open"]))
        invested += pos != 0
        next_bar = bars[i + 1]["timestamp"] if i + 1 < hi else None
        target = strategy.on_bar({
            "type": "tick", "step": i - lo, "mid": mid, "news": news.get(next_bar, []),
            "qualifier": {"bar": row["timestamp"], "next_bar": next_bar}
        }, equity)
        if target is not None:
            pending[i + delay] = target
        target = 0 if i + 1 == hi else pending.pop(i, pos)
        if target != pos:
            assert abs(target - pos) <= MAX_LOTS
            if not pos:
                entry_equity = equity
            cost = abs(target - pos) * LOT_T * mid * fee
            equity -= cost
            fees += cost
            if not target:
                trades.append(equity - entry_equity)
            pos = target
        peak = max(equity, peak)
        worst = min(worst, equity / peak - 1)
        hourly.append(equity / old - 1)
    assert math.isclose(sum(trades), equity - START, abs_tol=1e-6)
    sd = statistics.stdev(hourly)
    return dict(ret=equity / START - 1, count=len(trades), wins=sum(t > 0 for t in trades),
                hit=sum(t > 0 for t in trades) / max(1, len(trades)),
                sharpe=statistics.mean(hourly) / sd if sd else 0,
                drawdown=worst, fees=fees, hours=invested)


if __name__ == "__main__":
    bars, news = history()
    for label, start, stop, options in [
        ("All", 0, 1566, {}), ("Earlier", 0, 1045, {}), ("Recent", 1045, 1566, {}),
        ("Development", 1045, 1226, {}), ("Validation", 1226, 1396, {}),
        ("Holdout", 1396, 1566, {}), ("Holdout late", 1396, 1566, {"delay": 1}),
        ("Holdout 2x cost", 1396, 1566, {"fee": 2*COST}),
    ]:
        result = replay(bars, news, start, stop, **options)
        print(f"{label:16} {bars[start*BARS]['timestamp'][:10]} to {bars[stop*BARS-1]['timestamp'][:10]} "
              + ("{ret:+.2%} {wins}/{count} wins ({hit:.1%}) hourly Sharpe {sharpe:.5f} "
                 "drawdown {drawdown:.2%} costs ${fees:,.2f} invested {hours} hours").format(**result))
