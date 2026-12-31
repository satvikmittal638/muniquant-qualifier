"""Replay only the three local Challenge 13 CSVs. No server access needed."""
import csv
import statistics
from collections import defaultdict
from pathlib import Path
from math import sqrt

from my_bot import Strategy, THRESHOLD

ROOT = Path(__file__).resolve().parent
COST = 0.00025
CAPITAL = 1_000_000
TONNES = 25


def rows(filename):
    with (ROOT / filename).open(newline="") as f:
        return list(csv.DictReader(f))


def history():
    h = rows("prices_hourly.csv")
    daily = rows("prices_daily.csv")
    assert len(h) == len(daily) * 12 == 18792
    for i, d in enumerate(daily):
        block = h[i * 12:(i + 1) * 12]
        assert block[0]["timestamp"] == d["date"] + " 08:00"
        assert block[-1]["timestamp"] == d["date"] + " 19:00"
        assert block[0]["open"] == d["open"] and block[-1]["close"] == d["close"]
    assert all(a["close"] == b["open"] for a, b in zip(h, h[1:]))
    news = defaultdict(list)
    for n in rows("news.csv"):
        news[n["tradable_from_bar"]].append(n)
    return h, news


def replay(history_data, start, days=170, threshold=THRESHOLD, delay=0, allow_old=True, model=None):
    """Reset the detector and account, as at the start of a new competition."""
    h, events = history_data
    bars = h[12 * start:12 * (start + days)]
    assert len(bars) == 12 * days
    strategy = model if model is not None else Strategy(threshold, allow_old)
    equity = peak = CAPITAL
    pos = 0
    trade_pnl = fees = drawdown = 0.
    completed, returns, targets = [], [], []
    old_days = 0
    for i, b in enumerate(bars):
        opening, close = float(b["open"]), float(b["close"])
        previous = bars[i-1]["timestamp"] if i else ""
        for n in events.get(b["timestamp"], ()):
            strategy.on_headline(n)
        # The live feed's first opportunity is after the first hourly bar.
        if i:
            strategy.on_bar({"bar": previous, "next_bar": b["timestamp"]}, opening)
        old_days += int(strategy.old and i % 12 == 0)
        targets.append(strategy.target)
        target = targets[i-delay] if i >= delay else 0
        assert abs(target - pos) <= 5 and abs(target) <= 5
        assert abs(target) * opening * TONNES * (1 + COST) < equity
        before = equity
        exit_fee = abs(pos - target) * opening * TONNES * COST
        equity -= exit_fee
        fees += exit_fee
        if pos and pos * target <= 0:
            closing = abs(pos) * opening * TONNES * COST
            completed.append(trade_pnl - closing)
            trade_pnl = 0.
            exit_fee -= closing
        pos = target
        change = pos * TONNES * (close - opening)
        trade_pnl += change - exit_fee
        equity += change
        if pos and i == len(bars) - 1:
            closing = abs(pos) * close * TONNES * COST
            equity -= closing
            fees += closing
            completed.append(trade_pnl - closing)
        returns.append(equity / before - 1)
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
    assert abs(sum(completed) - (equity - CAPITAL)) < .001
    sd = statistics.pstdev(returns)
    sharpe = statistics.mean(returns) / sd if sd else 0.
    return dict(start=bars[0]["timestamp"][:10], end=bars[-1]["timestamp"][:10],
                return_pct=100*(equity/CAPITAL-1), trades=len(completed),
                hit_pct=100*sum(p > 0 for p in completed)/max(1,len(completed)),
                hourly_sharpe=sharpe, scaled_2040=sharpe*sqrt(2040),
                max_dd_pct=100*drawdown, fees=fees, old_days=old_days)


if __name__ == "__main__":
    data = history()
    results = []
    for label, options in [
        ("bot", {}), ("1 bar late", {"delay": 1}),
        ("0.55", {"threshold": .55}), ("0.65", {"threshold": .65}),
        ("no Tuesday", {"allow_old": False}),
    ]:
        for offset in range(36, 1397, 170):
            report = replay(data, offset, **options)
            results.append(dict(case=label, **{k:round(v, 6) if isinstance(v, float) else v
                                                for k,v in report.items()}))
            if label == "bot" or offset >= 1226:
                print(f"{label:12} {report['start']} to {report['end']}  "
                      f"{report['return_pct']:+6.2f}%  {report['trades']:3} trades  "
                      f"{report['hit_pct']:5.1f}% won  hourly SR {report['hourly_sharpe']:+.4f}  "
                      f"DD {report['max_dd_pct']:.2f}%  Tuesday model days {report['old_days']}")
    with (ROOT / "replays.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
