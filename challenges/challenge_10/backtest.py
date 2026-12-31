"""Replay the actual bot and compare fixed alternatives, all prices from challenge 10."""
from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
import numpy as np
import pandas as pd

from my_bot import BARS, HERE, Strategy

CAPITAL = 1_000_000
LOT = 25
FEE = 0.00025
H = pd.read_csv(HERE / "prices_hourly.csv", parse_dates=["timestamp"]).set_index("timestamp")
D = pd.read_csv(HERE / "prices_daily.csv", parse_dates=["date"]).set_index("date")
N = pd.read_csv(HERE / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
T = H.index
O, C = H.open.to_numpy(), H.close.to_numpy()
R = np.log(C/O)*1e4
HOUR, YEAR = T.hour.to_numpy(), T.year.to_numpy()
ND = len(D)
assert len(H) == ND*12 and T.is_monotonic_increasing and T.is_unique
assert np.array_equal(D.close, C[11::12]) and np.array_equal(O[1:], C[:-1])
assert np.array_equal(HOUR, np.tile(np.arange(8,20),ND))
assert (N.tradable_from_bar >= N.timestamp).all()


def lag(a, k=1, fill=0):
    x = np.roll(a, k)
    if k > 0:
        x[:k] = fill
    elif k < 0:
        x[k:] = fill
    return x


def roll(a, k):
    return pd.Series(a).rolling(k).sum().fillna(0).to_numpy()


def events(category, sentiment=None, window=None):
    a = N.category.eq(category)
    if sentiment:
        a &= N.sentiment.eq(sentiment)
    if window:
        a &= N.window.eq(window)
    return T.isin(N.tradable_from_bar[a])


def replay():
    """Tick by tick, starting flat. Every target is for the next bar."""
    feed = defaultdict(list)
    with (HERE / "news.csv").open(newline="") as f:
        for n in csv.DictReader(f):
            feed[n["tradable_from_bar"]].append(n)
    clock = T.strftime("%Y-%m-%d %H:%M").tolist() + [""]
    bot = Strategy(O[0])
    targets = np.zeros(len(H), dtype=int)
    for i in range(len(H)-1):
        nxt = clock[i+1]
        target = bot.on_bar(dict(step=i, mid=C[i], news=feed[nxt],
                                 qualifier=dict(bar=clock[i], next_bar=nxt)))
        targets[i+1] = targets[i] if target is None else target
    return targets


def streak(direction=1, count=3, duration=2):
    same = lag(roll(np.sign(R) == direction, count)) == count
    entry = same & (HOUR >= 8+count) & (HOUR <= 20-duration)
    return -direction * (roll(entry, duration) > 0).astype(int)


EP = events("ENERGY_COSTS", "positive")
EN = events("ENERGY_COSTS", "negative", "intraday") & ~EP
INV = events("INVENTORIES", "negative", "intraday")
SHORT = streak()
CORE = 3*EP + 1*EN + SHORT
three = lag(roll(np.sign(R),3))
NOON = roll(np.where((HOUR == 12) & (abs(three)==3), -np.sign(three), 0), 3).astype(int)
PRIOR = CORE + NOON
RESIZED = np.where(HOUR==8,3,1)*EP + SHORT + NOON
four = (HOUR>=12)&(HOUR<=18)&(lag(roll(R>0,4))==4)
large = four & (O*10000 >= lag(O,3)*10060)
LIVE = RESIZED - (large | lag(large))
SIGMA = pd.Series(lag(R)).rolling(96, min_periods=48).std().fillna(40).to_numpy()


def morning(k=1., start=12, horizon=3, length=3):
    past = lag(roll(R, length))
    signal = np.where((HOUR == start) & (np.abs(past) >= k * SIGMA * np.sqrt(length)),
                      -np.sign(past), 0)
    return roll(signal,horizon).astype(int)


@dataclass
class Result:
    net: float
    sharpe: float
    trades: int
    hit: float
    drawdown: float
    returns: np.ndarray


def simulate(target, start=0, stop=None, fee=FEE, delay=0):
    """Exact whole lots. Entry on open, costs on changes, liquidation on last close."""
    stop = len(R) if stop is None else stop
    p = np.array(target[start:stop], copy=True)
    p[0] = 0  # first snapshot is not a tradable tick
    if delay:
        p = lag(p, delay)
    assert np.array_equal(p,p.astype(int)) and np.max(abs(p)) <= 20
    o,c = O[start:stop],C[start:stop]
    old = lag(p)
    delta = p-old
    assert np.max(abs(delta)) <= 5
    costs = fee*abs(delta)*o*LOT
    pnl = p*(c-o)*LOT - costs
    pnl[-1] -= fee*abs(p[-1])*c[-1]*LOT
    eq = np.r_[CAPITAL,CAPITAL+pnl.cumsum()]
    assert np.all(abs(p)*o*(1+fee)*LOT <= eq[:-1]-costs)
    ret = pnl/eq[:-1]
    # At a reversal split the order cost between closing and opening lots.
    opened = np.flatnonzero((p!=0)&(old*p<=0))
    closed = np.flatnonzero((old!=0)&(old*p<=0))
    entry_eq = eq[opened] - fee*np.abs(old[opened])*o[opened]*LOT
    exit_eq = eq[closed] - fee*np.abs(old[closed])*o[closed]*LOT
    if p[-1]:
        exit_eq = np.r_[exit_eq,eq[-1]]
    assert len(entry_eq)==len(exit_eq)
    assert np.isclose((exit_eq-entry_eq).sum(),pnl.sum(),atol=1e-6)
    return Result(eq[-1]/CAPITAL-1,ret.mean()/ret.std() if ret.std() else 0.,
                  len(opened),np.mean(exit_eq>entry_eq) if len(opened) else 0.,
                  (eq/np.maximum.accumulate(eq)-1).min(),ret)


def windows(target, first=0):
    """Every possible 170-trading-day start, resetting cash and position."""
    return pd.DataFrame([(D.index[i],b.sharpe,b.net,b.trades) for i in range(first,ND-169)
                         for b in [simulate(target,i*12,i*12+BARS)]],
                        columns=['start','sharpe','net','trades']).set_index('start')


def display(p):
    print('period              net    hourly SR   trades     hit     worst DD')
    for tag,a,b in [('all',0,len(R))]+[(str(i),np.where(YEAR==i)[0][0],np.where(YEAR==i)[0][-1]+1)
                                      for i in range(2021,2027)]+[
            ('2024 onward',np.where(YEAR>=2024)[0][0],len(R)),
            ('2025 onward',np.where(YEAR>=2025)[0][0],len(R)),
            ('last 170 days',len(R)-BARS,len(R))]:
        v=simulate(p,a,b)
        print(f'{tag:15} {v.net:8.2%} {v.sharpe:10.5f} {v.trades:7d} {v.hit:8.2%} {v.drawdown:10.2%}')
    w=windows(p)
    print(w.groupby(w.index.year).sharpe.agg(['min','median','max']).round(4))


if __name__ == "__main__":
    actual = replay()
    np.testing.assert_array_equal(actual,LIVE)
    display(actual)
