"""Offline replay. The live strategy and history reader are imported verbatim."""
import math
import statistics
from datetime import date

from my_bot import COST_BPS, Day, Strategy, history, live_strategy

INITIAL = 1_000_000
LOT = 25


def replay(strategy, bars, lag=0, clips=1):
    """Signal at each open, then learn from that bar. Each clip can change five lots."""
    positions, queued = [], [0] * lag
    pos = 0
    for stamp, opening, closing, news in bars:
        weekday = date.fromisoformat(stamp[:10]).weekday()
        hour = int(stamp[11:13])
        if hour == 8:
            day, moves = Day(), []
        for event in news:
            day.on_headline(event, hour)
        queued.append(strategy.on_bar(weekday, hour, day))
        target = queued.pop(0)
        pos += max(-5 * clips, min(5 * clips, target - pos))
        positions.append(pos)
        moves.append(10000 * math.log(closing / opening))
        if hour == 19:
            strategy.finish_day(weekday, day, moves)
    return positions


def metrics(bars, positions, cost=COST_BPS):
    equity = peak = INITIAL
    worst = 0
    trades, returns = [], []
    prev = 0
    for i, ((stamp, opening, closing, _), pos) in enumerate(zip(bars, positions)):
        before = equity
        fee = opening * LOT * cost / 10000
        if prev and prev * pos <= 0:
            trades.append(equity - abs(prev) * fee - entry)
        if pos and prev * pos <= 0:
            entry = equity - abs(prev) * fee
        equity -= abs(pos - prev) * fee
        assert abs(pos) * LOT * opening <= equity and abs(pos) <= 5 and abs(pos - prev) <= 10
        equity += pos * LOT * (closing - opening)
        if i == len(bars) - 1 and pos:
            equity -= abs(pos) * closing * LOT * cost / 10000
            trades.append(equity - entry)
        peak = max(peak, equity)
        worst = min(worst, equity / peak - 1)
        returns.append(equity / before - 1)
        prev = pos
    assert math.isclose(sum(trades), equity - INITIAL, abs_tol=1e-5)
    sharpe = statistics.mean(returns) / (statistics.stdev(returns) or 1)
    return (100 * (equity / INITIAL - 1), len(trades),
            100 * sum(p > 0 for p in trades) / max(1, len(trades)), sharpe, 100 * worst)


def report(bars, positions):
    print("Period                     Return   Trades  Win rate  Hourly SR   Max DD")
    for label, start, end in [
        ("All", 0, len(bars)),
        ("First 70%", 0, 1279 * 12),
        ("Middle 15%", 1279 * 12, 1553 * 12),
        ("Last 15%", 1553 * 12, len(bars)),
        ("Last 170 days", len(bars) - 2040, len(bars)),
    ]:
        result = metrics(bars[start:end], positions[start:end])
        print(f"{label:23s} {result[0]:8.2f}% {result[1]:7d} {result[2]:8.1f}% "
              f"{result[3]:10.4f} {result[4]:7.2f}%")
    blocks = [metrics(bars[i-2040:i], positions[i-2040:i]) for i in range(len(bars), 2039, -2040)]
    print("Non-overlapping 170-day blocks, oldest first")
    for ret, count, hit, sr, dd in reversed(blocks):
        print(f"{ret:7.2f}% {count:4d} trades {hit:5.1f}% wins  SR {sr:7.4f}  DD {dd:6.2f}%")


if __name__ == "__main__":
    data = list(history())
    for production in (False, True):
        model = Strategy(production=production)
        print("Weekdays + rolling production" if production else "Weekdays only")
        path = replay(model, data)
        report(data, path)
        if production:
            print(f"Next-day coefficient {model.beta:.2f} bps, variance {model.variance:.3f}")
            print("Full history with twice the costs", metrics(data, path, 2 * COST_BPS))
            print("Full history with a one-hour delay", metrics(data, replay(Strategy(), data, lag=1)))

    for clips in (1,2):
        model = live_strategy()
        print(f"Updated live settings, {clips} clip(s) available per bar")
        path = replay(model, data, clips=clips)
        report(data, path)
        print(f"Next-day coefficient {model.beta:.2f} bps, variance {model.variance:.3f}")
