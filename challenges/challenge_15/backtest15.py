"""Reproduce challenge 15 results from the two local CSVs, with whole-lot costs."""
from collections import defaultdict
import csv
import math
from statistics import mean, pstdev

from my_bot import CLIP, MAX_CLIPS, ROOT, Strategy

COST = 0.00025
START = 1_000_000
LOT = 25
BLOCK = 170 * 12


def history():
    with (ROOT / "prices_hourly.csv").open() as f:
        bars = list(csv.DictReader(f))
    news = defaultdict(list)
    with (ROOT / "news.csv").open() as f:
        for item in csv.DictReader(f):
            news[item["tradable_from_bar"]].append(item)
    return bars, news


def simulate(bars, news, first, last, delay=0, pair_only=False):
    # Warm up exclusively from completed bars before the requested test period.
    warm = max(0, first - 12)
    prices = [float(bars[0]["open"])] + [float(b["close"]) for b in bars[:warm]]
    strategy = Strategy(prices, adaptive=not pair_only, analyst=not pair_only)
    for b in bars[warm:first]:
        for item in news[b["timestamp"]]:
            strategy.on_headline(item)
        strategy.on_bar(b["timestamp"])
        strategy.update(float(b["close"]))
    equity, peak, drawdown = START, START, 0
    pos = pnl = wins = trades = orders = 0
    hourly = []
    pending = 0
    for i in range(first, last):
        b = bars[i]
        stamp = b["timestamp"]
        op, cl = float(b["open"]), float(b["close"])
        assert op == strategy.closes[-1]
        for n in news[stamp]:
            strategy.on_headline(n)
        want = strategy.on_bar(stamp)
        if pair_only and len(strategy.news.get(stamp[:10], {})) < 2:
            want = 0
        if i == first:
            want = 0       # The initial snapshot cannot submit an opening order.
        if delay:
            want, pending = pending, want
        qty = max(-CLIP*MAX_CLIPS, min(CLIP*MAX_CLIPS, want - pos))
        target = pos + qty
        assert abs(target) <= 20 and abs(target) * LOT * op * (1 + COST) <= equity
        cost = abs(qty) * op * LOT * COST
        orders += math.ceil(abs(qty)/CLIP)
        if pos and pos * target <= 0:
            # Attribute the closing half of a reversal to the outgoing position.
            closing = abs(pos) * op * LOT * COST
            wins += int(pnl > closing)
            trades += 1
            pnl = closing
        pos = target
        delta = pos * LOT * (cl - op) - cost
        pnl += delta
        if i == last - 1 and pos:
            closing = abs(pos) * LOT * cl * COST
            delta -= closing
            wins += int(pnl > closing)
            trades += 1
        hourly.append(delta / equity)
        equity += delta
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
        strategy.update(cl)
    sharpe = mean(hourly) / pstdev(hourly) if pstdev(hourly) else 0.0
    return dict(start=bars[first]["timestamp"][:10], end=bars[last - 1]["timestamp"][:10],
                net_pct=100 * (equity / START - 1), trades=trades, hit_pct=100 * wins / max(trades, 1),
                hourly_sharpe=sharpe, annualized=sharpe * math.sqrt(252 * 12),
                max_dd_pct=drawdown * 100, orders=orders)


def main():
    bars, news = history()
    print("Scenario           Start        End        Net %  Trades  Win %   Hourly   Ann.   Max DD %")
    def show(label, first, last, **kw):
        result = simulate(bars, news, first, last, **kw)
        print(f"{label:<18} " + ("{start}   {end}  {net_pct:6.2f}  {trades:5d}  {hit_pct:5.1f}  "
                                    "{hourly_sharpe:7.4f}  {annualized:5.2f}   {max_dd_pct:5.2f}").format(**result))
    end = len(bars)
    show("Full", 0, end)
    show("News alone", 0, end, pair_only=True)
    show("Full delayed 1h", 0, end, delay=1)
    for year in range(2021, 2027):
        idx = [i for i,b in enumerate(bars) if b["timestamp"].startswith(str(year))]
        show(str(year), min(idx), max(idx)+1)
    for j in range(end // BLOCK, 0, -1):
        show("170 days", end - j * BLOCK, end - (j-1) * BLOCK)
    show("Latest news only", end - BLOCK, end, pair_only=True)
    show("Latest delayed 1h", end - BLOCK, end, delay=1)


if __name__ == "__main__":
    main()
