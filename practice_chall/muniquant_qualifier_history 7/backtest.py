"""Offline challenge 7 replay. Standard library plus the provided client's httpx dependency."""
import csv
from collections import defaultdict
from math import sqrt
from statistics import fmean, pstdev
from my_bot import ROOT, Strategy

COST = 0.00025
START = 1_000_000


def load(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def feed():
    news = defaultdict(list)
    for n in load("news.csv"):
        news[n["tradable_from_bar"]].append(n)
    rows = load("prices_hourly.csv")
    assert len(rows) == 15660
    assert all(a["close"] == b["open"] and a["timestamp"] < b["timestamp"] for a,b in zip(rows,rows[1:]))
    return [(bar, news[bar["timestamp"]]) for bar in rows]


def replay(data, fixed=False, delay=0, version=3):
    strategy = Strategy()
    equity = peak = START
    dd = 0
    path, trades, orders = [], [], []
    desired = pos = 0
    entry = None
    for j, (bar, headlines) in enumerate(data):
        for n in headlines:
            strategy.on_headline(n)
        target = strategy.on_bar({"next_bar": bar["timestamp"]}, version=1 if fixed else version)
        if target is not None:
            if bar["timestamp"].endswith("16:00"):
                desired = min(desired, target)
            else:
                desired = 3 if target and fixed else target
        orders.append(desired)
        lots = orders[j-delay] if j >= delay else 0
        op, cl = float(bar["open"]), float(bar["close"])
        assert lots <= 5 and 25 * lots * op * (1+COST) <= equity
        if lots and not pos:
            entry = (bar["timestamp"], lots, equity)
        fee = abs(lots-pos) * COST * op * 25
        if not lots and pos:
            trades.append((entry[0], entry[1], equity-fee-entry[2]))
        pnl = (cl-op)*25*lots - fee
        path.append(pnl/equity)
        equity += pnl
        peak = max(peak,equity)
        dd = max(dd,1-equity/peak)
        pos = lots
    assert pos == 0 and abs(sum(t[2] for t in trades) - (equity-START)) < .001
    hit = sum(t[2] > 0 for t in trades) / len(trades)
    ratio = fmean(path)/pstdev(path)
    return (equity/START-1,len(trades),hit,ratio,ratio*sqrt(252*12),dd)


def show(label, result):
    ret,n,hit,ratio,sr,dd = result
    print(f"{label:24} {ret:+8.2%} {n:6d} {hit:7.2%} {ratio:8.4f} {sr:7.2f} {dd:7.2%}")


if __name__ == "__main__":
    data = feed()
    print("Period                     Return Trades     Hit   Hourly  Annual  Max DD")
    show("All 1305 days", replay(data))
    show("First 850 days", replay(data[:850*12]))
    show("Last 455 days", replay(data[850*12:]))
    show("All, version 2", replay(data, version=2))
    show("All, original exits", replay(data, version=1))
    show("All, constant 3 lots", replay(data, fixed=True))
    show("All, all fills 1h late", replay(data, delay=1))
    for d in range(115,1305,170):
        show(f"Days {d+1}-{d+170}", replay(data[d*12:(d+170)*12]))
    windows = [replay(data[j*12:(j+170)*12]) for j in range(1136)]
    print(f"Rolling 170 days, {sum(row[0]>0 for row in windows)}/{len(windows)} positive, "
          f"returns {min(r[0] for r in windows):+.2%} to {max(r[0] for r in windows):+.2%}, "
          f"trades {min(r[1] for r in windows)} to {max(r[1] for r in windows)}")
