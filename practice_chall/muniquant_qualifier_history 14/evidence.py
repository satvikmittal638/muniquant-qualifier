"""Reproduce the weekday interaction, headline event study, and cost comparisons."""
import math
from statistics import mean, stdev
from backtest import BARS, dataset, simulate
from strategy import Strategy


def events(rows):
    groups = {}
    for i, (bar, weekday, price, _, news, _) in enumerate(rows):
        if bar.endswith('08:00'):
            geo = any(item['window'] == 'after_close' and item['category'] == 'GEOPOLITICS'
                      and item['sentiment'] == 'positive' for item in news)
            key = f"{weekday}, {'present' if geo else 'absent'}"
            groups.setdefault(key, []).append(10000 * math.log(rows[i + 11][3] / price))
        for item in news:
            category = item['category']
            if item['window'] != 'intraday' or item['sentiment'] != 'positive':
                continue
            if category not in ('MACRO', 'INVENTORIES'):
                continue
            duration = 1 if category == 'MACRO' else min(3, 12 - i % 12)
            end = rows[i + duration - 1][3]
            groups.setdefault(category, []).append(10000 * math.log(end / price) / duration)
    print('Event                count    mean bp    std error')
    for name, values in sorted(groups.items()):
        error = stdev(values) / math.sqrt(len(values)) if len(values) > 1 else math.nan
        print(f'{name:20s} {len(values):5d} {mean(values):10.2f} {error:10.2f}')


if __name__ == '__main__':
    rows = dataset()
    print('Weekdays show full day bp. Headlines show average bp per tradable hour.')
    for start, stop in [(0, 1487), (0, 1253), (1253, 1487), (1487, 1657), (1657, 1827)]:
        sample = rows[start * 12:stop * 12]
        print(sample[0][0][:10], sample[-1][0][:10])
        events(sample)
    for offset in (-2 * BARS, -BARS):
        sample = rows[offset:][:BARS]
        print(sample[0][0][:10], 'through', sample[-1][0][:10])
        for title, params in [('Tuesday only',dict(macro_bp=0)), ('Macro only',dict(tuesdays=False)),
                              ('Combined',{}), ('Plus inventory',dict(inventory_bp=-12))]:
            for delay in [False, True]:
                ret, count, hit, sr, *_ = simulate(sample, Strategy(**params), delayed=delay)
                print(f'{title:16} delay={int(delay)} {ret:+6.2f}%  {count:3d} trades {hit:5.1f}% won  SR/hr {sr:+.5f}')
