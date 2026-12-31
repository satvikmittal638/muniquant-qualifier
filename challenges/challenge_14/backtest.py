"""Run separate 170-day historical sessions. Standard library only."""
from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from strategy import Strategy, update_variance, FEE_BP, TONNES

ROOT = Path(__file__).resolve().parent
BARS = 170 * 12
START = 1_000_000


def dataset():
    with (ROOT / 'news.csv').open() as stream:
        news = defaultdict(list)
        for item in csv.DictReader(stream):
            news[item['tradable_from_bar']].append(item)
    bars = []
    var = 1.
    with (ROOT / 'prices_hourly.csv').open() as stream:
        for row in csv.DictReader(stream):
            bar = row['timestamp']
            price, close = float(row['open']), float(row['close'])
            assert not bars or bars[-1][3] == price
            bars.append((bar, row['weekday'], price, close, news[bar], var))
            var = update_variance(var, int(bar[11:13]), price, close)
    return bars


def simulate(rows, strategy, delayed=False):
    equity = peak = START
    drawdown = 0.
    held = queued = actions = 0
    pnl = 0.
    trades, returns = [], []
    for k, (bar, weekday, price, close, news, var) in enumerate(rows):
        prior = equity
        want = strategy.target(bar, weekday, news, var, price, held)
        if delayed:
            queued, want = want, max(held - 5, min(held + 5, queued))
        if k == 0:  # snapshot has opening news but orders start after the first tick
            want = 0
        assert abs(want) <= 5 and abs(want - held) <= 5
        assert abs(want) * price * TONNES * 1.00025 <= equity
        fee = price * TONNES * FEE_BP / 10000
        if held and held * want <= 0:
            trades.append(pnl - abs(held) * fee)
            pnl = 0.
        cost = abs(want - held) * fee
        actions += int(want != held)
        if want:
            pnl -= (abs(want) if held * want <= 0 else abs(want - held)) * fee
        held = want
        gross = held * TONNES * (close - price)
        equity += gross - cost
        pnl += gross
        if k == len(rows) - 1 and held:
            final_fee = abs(held) * close * TONNES * FEE_BP / 10000
            equity -= final_fee
            trades.append(pnl - final_fee)
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
        returns.append(equity / prior - 1)
    assert abs(sum(trades) - (equity - START)) < .00001
    sr = statistics.mean(returns) / (statistics.pstdev(returns) or 1.)
    return ((equity / START - 1) * 100, len(trades), 100 * sum(x > 0 for x in trades) / max(1,len(trades)),
            sr, sr * math.sqrt(BARS), drawdown * 100, actions)


def show(rows, **params):
    metrics = simulate(rows, Strategy(**params))
    print(rows[0][0][:10], rows[-1][0][:10],
          '%+7.2f%% %4d %5.1f%% %+7.4f %+6.2f %5.2f%% %4d' % metrics)


if __name__ == '__main__':
    data = dataset()
    print('Start      End          Return   N    Hit   SR/hr  SR170    DD  Orders')
    for offset in range(len(data) % BARS, len(data), BARS):
        if offset == len(data) - 2 * BARS:
            print('Final two windows')
        show(data[offset:offset + BARS])
