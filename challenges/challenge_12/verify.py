"""Independent checks of the two supplied analyses. Uses challenge 12 CSVs only."""
from pathlib import Path
import numpy as np
import pandas as pd

from backtest import replay, Strategy, history

ROOT = Path(__file__).resolve().parent
n = pd.read_csv(ROOT / 'news.csv', parse_dates=['timestamp', 'tradable_from_bar'])
h = pd.read_csv(ROOT / 'prices_hourly.csv', parse_dates=['timestamp']).set_index('timestamp')
d = pd.read_csv(ROOT / 'prices_daily.csv', parse_dates=['date']).set_index('date')
dow = d.index.dayofweek.to_numpy()
hour = np.arange(8, 20)
year = d.index.year.to_numpy()
tu, we = dow == 1, dow == 2
op = h.open.to_numpy().reshape(-1, 12)
cl = h.close.to_numpy().reshape(-1, 12)
assert np.array_equal(op[:, 0], d.open) and np.array_equal(cl[:, -1], d.close)
assert np.array_equal(op.ravel()[1:], cl.ravel()[:-1])
r = (cl/op - 1) * 10000
ret = (d.close/d.open - 1).to_numpy() * 10000


def event(category, window, sentiment):
    rows = n[(n.category == category) & (n.window == window) & (n.sentiment == sentiment)]
    first = rows.groupby(rows.tradable_from_bar.dt.normalize()).tradable_from_bar.min()
    return first.dt.hour.reindex(d.index).fillna(20).to_numpy().astype(int)


supply = event('SUPPLY_DISRUPTION', 'pre_open', 'positive') < 20
analyst = event('ANALYST_RESEARCH', 'intraday', 'negative')
production = event('PRODUCTION', 'pre_open', 'negative') < 20
disruption = event('SUPPLY_DISRUPTION', 'intraday', 'positive') < 20


def spread(x, present, mask):
    a, b = x[mask & present], x[mask & ~present]
    diff = a.mean() - b.mean()
    t = diff / np.sqrt(a.var(ddof=1)/a.size + b.var(ddof=1)/b.size)
    print(f"{a.size:4} {a.mean():7.2f} | {b.size:4} {b.mean():7.2f} | {diff:8.2f} {t:6.2f}")


def signals():
    cells = n.groupby(['category', 'sentiment', 'window', 'weekday', n.timestamp.dt.date]).size()
    counts = cells.groupby(level=[0, 1, 2, 3]).agg(['sum', 'max'])
    single = counts[counts['max'] == 1]
    print(len(counts), 'cells,', len(single), 'never duplicate;', n.headline.nunique(), 'headline strings')
    print(single[single['sum'] >= 50])
    print('Tue / Wed / production / Wed to Thu: n and mean bps when present | absent | spread and Welch t')
    for since in (2019, 2025, 2026):
        print(since, 'onward')
        mask = year >= since
        spread(ret, supply, mask & tu)
        spread(ret, analyst < 20, mask & we)
        spread(ret, production, mask)
        spread(np.r_[ret[1:], np.nan], disruption, mask & we)
    print('Quarterly production spreads')
    q = pd.Series(ret, index=d.index).groupby([d.index.to_period('Q'), production]).mean().unstack()
    print((q[True] - q[False]).round(2).to_string())
    prices = np.column_stack([op, cl[:, -1]])
    trigger = prices[np.arange(len(d)), analyst-8]
    before = (trigger/op[:, 1] - 1)*10000
    after = (cl[:, -1]/trigger - 1)*10000
    print('Wed year | wait long from 09 | after arrival | late >=18 | at 19. Gross, bps')
    for y in [None, *range(2020, 2027)]:
        mask = we if y is None else we & (year == y)
        print(y, *(f'{len(v):3d} {v.mean():7.2f}' for v in [
            before[mask & (analyst > 9)], after[mask & (analyst < 20)],
            after[mask & (analyst >= 18) & (analyst < 20)], after[mask & (analyst == 19)]]))
    print('Before arrival, mean when present', r[we[:, None] & (analyst[:, None] < 20)
                                                      & (hour < analyst[:, None])].mean())
    print('Tuesday positive hours (present/absent)', *(sum(r[tu & (supply == s)].mean(axis=0) > 0)
                                                       for s in [True, False]))


def weights():
    # These are target equity fractions. Re-size only if the fraction changes.
    tue = np.where(tu, np.where(supply, .30, -1.), 0.)[:, None] * np.ones((1, 12))
    quiet = .192 / (.192 + .808 * (19-hour)/11)
    long = np.where(hour >= 14, quiet*.84, 0)
    short = -np.minimum(1, 2.5 / np.maximum(1, 20-analyst[:, None]))
    wed = np.where(we[:, None], np.where(hour < analyst[:, None], long,
                                        np.where(short <= -.35, short, 0)), 0)
    extra = wed.copy()
    extra[we & (analyst < 20), -1] = np.minimum(-.8, extra[we & (analyst < 20), -1])
    simple = np.where(we[:, None], np.where(hour >= analyst[:, None], -.40, np.where(hour >= 9, .30, 0)), 0)
    trap = .50 * (production & ~tu & ~we)[:, None]
    return {'S1': tue, 'S1b': np.minimum(0, tue), 'S2a': simple, 'S2b': wed,
            'S3': tue + wed, 'S3b': tue + extra,
            'S5': tue + extra + trap,
            'S4': tue + extra - .6*((dow == 3) & ~np.roll(disruption, 1))[:, None]}


def simulate(target, starts, length, clip=40, fixed=False, skip_first=False):
    """Vectorized across windows. Each window starts flat with $1M."""
    starts = np.asarray(starts) * 12
    eq = np.full(len(starts), 1e6)
    pos = np.zeros_like(eq)
    count = np.zeros_like(eq)
    prev = np.zeros_like(eq)
    goal = np.zeros_like(eq)
    sr1, sr2 = np.zeros_like(eq), np.zeros_like(eq)
    top, drawdown = eq.copy(), np.zeros_like(eq)
    target, o, c = target.ravel(), op.ravel(), cl.ravel()
    steps = 12*length
    for j in range(steps):
        i = starts + j
        w = np.zeros_like(eq) if j == 0 and skip_first else target[i]
        price = o[i] * 25
        if fixed:
            goal = w
        else:
            lots = np.floor(abs(w)*eq / (price*(1 + .00025*np.sign(w))))
            goal = np.where(w != prev, np.sign(w)*np.minimum(20, lots), goal)
        change = np.clip(goal-pos, -clip, clip)
        next_pos = pos + change
        count += (pos != 0) & (pos*next_pos <= 0)
        pnl = next_pos*(c[i]-o[i])*25 - abs(change)*price*.00025
        if j == steps-1:
            pnl -= abs(next_pos)*c[i]*25*.00025
            count += next_pos != 0
        x = pnl/eq
        sr1 += x
        sr2 += x*x
        eq += pnl
        top = np.maximum(top, eq)
        drawdown = np.minimum(drawdown, eq/top - 1)
        pos, prev = next_pos, w
    sr = sr1/steps / np.sqrt((sr2 - sr1**2/steps)/(steps-1))
    return np.column_stack([sr, (eq/1e6-1)*100, count, drawdown*100])


def compare():
    paths = weights()
    rows = list(history())
    paths['Weekdays'] = np.array(replay(Strategy(production=False), rows))
    paths['Bot'] = np.array(replay(Strategy(), rows))
    for name, target in paths.items():
        fixed = name in ('Weekdays', 'Bot')
        print(name, 'hourly SR | x sqrt(3024) | return % | trades | max DD %')
        for lo, hi in [(2020, 2026), (2020, 2023), (2024, 2026), (2025, 2026), (2026, 2026)]:
            starts = np.where((year >= lo) & (year <= hi))[0]
            sr, gain, count, dd = simulate(target, [starts[0]], len(starts), fixed=fixed)[0]
            print(f'{lo}-{hi} {sr:.4f} {sr*np.sqrt(3024):.2f} {gain:.2f} {count:.0f} {dd:.2f}')
        starts = np.arange(len(d)-169)
        v = simulate(target, starts, 170, fixed=fixed)
        print('170-day windows', len(starts), 'minimum/median SR, positive %, min trades',
              np.round([v[:, 0].min(), np.median(v[:, 0]), 100*np.mean(v[:, 0]>0), v[:, 2].min()], 4))
        if name in ('S3', 'Weekdays', 'Bot'):
            monday = starts[dow[starts] == 0]
            actual = simulate(target, monday, 170, fixed=fixed, skip_first=True)
            print('Monday starts, first hour flat', len(actual), 'minimum/median SR, positive %, min trades',
                  np.round([actual[:, 0].min(), np.median(actual[:, 0]), 100*np.mean(actual[:, 0]>0),
                            actual[:, 2].min()], 4))
        if name == 'S3':
            print('S3 limited to five lots of adjustment per bar, latest 170 days',
                  simulate(target, [len(d)-170], 170, clip=5).round(4))
            print('S3 with ideal fills, latest 170 days', v[-1].round(4))


if __name__ == '__main__':
    signals()
    compare()
