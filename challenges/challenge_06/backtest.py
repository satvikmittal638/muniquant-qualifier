"""Offline replay of my_bot.py using only this directory's challenge CSVs."""
from __future__ import annotations

import csv
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

from my_bot import Strategy, trade

ROOT = Path(__file__).resolve().parent
START = 1_000_000
TONNES = 25
COST = 0.00025
HOURS = 12
SESSION = 170 * HOURS


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def history():
    daily = rows("prices_daily.csv")
    bars = rows("prices_hourly.csv")
    news = defaultdict(list)
    for n in rows("news.csv"):
        assert n["timestamp"] <= n["tradable_from_bar"]
        news[n["tradable_from_bar"]].append(n)
    assert len(bars) == HOURS * len(daily)
    for i, b in enumerate(bars):
        b["open"], b["close"] = float(b["open"]), float(b["close"])
        assert i == 0 or bars[i - 1]["close"] == b["open"]
        assert b["timestamp"] == daily[i // HOURS]["date"] + f" {8+i%HOURS:02}:00"
        if i % HOURS == 0:
            assert b["open"] == float(daily[i // HOURS]["open"])
        if i % HOURS == HOURS - 1:
            assert b["close"] == float(daily[i // HOURS]["close"])
    return daily, bars, news


class Replay:
    """Mark the old holding through each bar, then charge fills at that close."""
    def __init__(self, bars, news, delay=False, cost=COST):
        self.bars, self.news = bars, news
        self.cost, self.delay = cost, delay
        self.pos, self.pending = 0, None
        self.equity = self.peak = self.before_trade = START
        self.drawdown = self.gross = 0.0
        self.returns, self.trades, self.held = [], [], []
        self.orders = 0

    def position(self):
        return self.pos

    def fill(self, target):
        # A reversal closes one trade and starts another at the same mid.
        fee = self.mid * TONNES * self.cost
        if self.pos and target * self.pos <= 0:
            self.equity -= fee * abs(self.pos)
            self.trades.append(self.equity - self.before_trade)
            self.pos = 0
        if not self.pos and target:
            self.before_trade = self.equity
        self.equity -= fee * abs(target - self.pos)
        self.pos = target
        leverage = abs(target) * self.mid * TONNES / self.equity
        assert leverage <= 1 and abs(target) <= 20
        self.gross = max(self.gross, leverage)

    def order(self, side, qty):
        assert 0 < qty <= 5 and side in ("buy", "sell")
        assert not self.ordered
        self.orders += 1
        self.ordered = True
        target = self.pos + (qty if side == "buy" else -qty)
        if self.delay:
            self.pending = target
        else:
            self.fill(target)

    def stream(self):
        yield dict(type="snapshot", state="ready", news=self.news.get(self.bars[0]["timestamp"], []))
        for i, b in enumerate(self.bars):
            nxt = self.bars[i+1]["timestamp"] if i+1 < len(self.bars) else None
            before, self.mid, self.ordered = self.equity, b["close"], False
            self.held.append(self.pos)
            self.equity += self.pos * TONNES * (self.mid - b["open"])
            if self.pending is not None:
                self.fill(self.pending)
                self.pending = None
            if nxt is None:
                self.fill(0)  # automatic end-of-session close
            yield dict(type="tick", step=i, mid=self.mid, news=self.news.get(nxt, []),
                       qualifier=dict(bar=b["timestamp"], next_bar=nxt))
            self.returns.append(self.equity / before - 1)
            self.peak = max(self.peak, self.equity)
            self.drawdown = max(self.drawdown, 1 - self.equity / self.peak)
        yield dict(type="finished")

    def run(self):
        trade(self, log=lambda _: None)
        assert self.pos == 0 and len(self.returns) == len(self.bars)
        assert math.isclose(sum(self.trades), self.equity - START, abs_tol=1e-6)
        return self

    @property
    def sharpe(self):
        sd = stats.pstdev(self.returns)
        return stats.mean(self.returns) / sd * math.sqrt(SESSION) if sd else 0

    def report(self, label):
        hit = sum(t > 0 for t in self.trades) / len(self.trades) if self.trades else 0
        print(f"{label:20} {self.equity/START-1:9.2%} {len(self.trades):6d} {hit:8.2%}"
              f" {self.sharpe:8.3f} {self.drawdown:8.2%} {self.gross:8.2%}")


def verify_targets(daily, news, held):
    """Independent calculation by publication date against the hourly stream."""
    events = {n["timestamp"][:10] for batch in news.values() for n in batch
              if n["category"] == "TRADE_POLICY" and n["sentiment"] == "negative"
              and n["window"] == "after_close" and float(n["strength"]) >= .60}
    for i, row in enumerate(daily):
        wd = row["weekday"]
        lots = 0
        if wd in ("Wed", "Thu", "Fri"):
            event = daily[i-2]["date"] in events
            if wd == "Wed":
                lots = -3 if event else 2
            elif event:
                # Compare integer half-dollar ticks to avoid threshold rounding.
                prev = daily[i-1]
                amt = int(float(prev["close"]) * 2)
                base = int(float(prev["open"]) * 2)
                lots = -sum(200 * amt < k * base for k in (199, 201, 203))
            elif float(row["open"]) > float(daily[i-2]["open"]):
                lots = 2 if wd == "Thu" else 1
        assert held[12*i:12*i+12] == [lots]*12, (row["date"], lots)


def check_feed():
    s = Strategy()
    event = dict(category="TRADE_POLICY", sentiment="negative", strength="0.600",
                 window="after_close", timestamp="2026-12-21 22:00",
                 tradable_from_bar="2026-12-22 08:00")
    assert s.update(dict(type="tick", step=11, recovered=True, news=[event, event])) is None
    tick = dict(type="tick", step=23, mid=2500, news=[],
                qualifier=dict(bar="2026-12-22 19:00", next_bar="2026-12-23 08:00"))
    assert s.update(tick) == -3
    assert s.update(tick) is None
    assert Strategy().update(tick) == 0  # missing Monday batch
    for change in (dict(strength=.599), dict(window="pre_open"), dict(sentiment="positive"),
                   dict(category="MACRO")):
        s = Strategy()
        assert s.update(dict(type="tick", step=11, mid=2490, news=[event | change],
                             qualifier=dict(bar="2026-12-21 19:00", next_bar="2026-12-22 08:00"))) == 0
        assert s.update(tick) == 2
    assert Strategy().update({"type": "tick", "news": [None, {}]}) is None


def signal_summary(daily, news):
    print("Mean Wed–Fri open-to-close market move in basis points before costs")
    print("Period             Event    No event     Event days")
    for start, end in [(0, 435), (435, 870), (870, 1305), (0, 1305)]:
        moves = {True: [], False: []}
        for i in range(start, end):
            row = daily[i]
            if row["weekday"] not in ("Wed", "Thu", "Fri"):
                continue
            batch = news[daily[i-1]["date"] + " 08:00"]
            event = any(n["category"] == "TRADE_POLICY" and n["window"] == "after_close"
                        and n["sentiment"] == "negative" and float(n["strength"]) >= .60 for n in batch)
            moves[event].append(10000 * (float(row["close"]) / float(row["open"]) - 1))
        label = "All history" if end - start == len(daily) else daily[start]["date"]
        print(f"{label:16} {stats.mean(moves[True]):7.1f} {stats.mean(moves[False]):11.1f}"
              f" {len(moves[True]):14d}")


def main():
    check_feed()
    daily, bars, news = history()
    signal_summary(daily, news)
    print("Sample               Net return Trades      Hit   Sharpe   Max DD   Max wt")
    full = Replay(bars, news).run()
    verify_targets(daily, news, full.held)
    full.report("All history")
    for i in range(0, len(daily), 435):
        Replay(bars[12*i:12*(i+435)], news).run().report(daily[i]["date"])
    recent = bars[-SESSION:]
    Replay(recent, news).run().report("Last 170 days")
    Replay(recent, news, cost=2*COST).run().report("Double costs")
    Replay(recent, news, delay=True).run().report("One bar late")
    windows = [Replay(bars[i:i+SESSION], news).run() for i in range(0, len(bars)-SESSION+1, 60)]
    print(f"Overlapping 170-day windows starting on Mondays ({len(windows)})")
    for name, values in (("Sharpe", [x.sharpe for x in windows]),
                         ("Net return %", [(x.equity/START-1)*100 for x in windows]),
                         ("Completed trades", [len(x.trades) for x in windows])):
        print(f"{name:18} min {min(values):.3f}, median {stats.median(values):.3f}, max {max(values):.3f}")
    print("All hourly positions match the independent daily rule. Feed checks passed.")


if __name__ == "__main__":
    main()
