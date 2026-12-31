"""Independent challenge 11 checks. Run offline with NumPy, pandas and SciPy."""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

from backtest import history, replay
from my_bot import COST, LOT_T, Strategy, HERE

h = pd.read_csv(HERE / "prices_hourly.csv", parse_dates=["timestamp"])
d = pd.read_csv(HERE / "prices_daily.csv", parse_dates=["date"])
n = pd.read_csv(HERE / "news.csv", parse_dates=["tradable_from_bar"])
pd.testing.assert_series_equal(h.timestamp.iloc[::12].dt.normalize().reset_index(drop=True), d.date,
                              check_names=False)
assert (h.open.iloc[::12].to_numpy() == d.open).all()
assert (h.close.iloc[11::12].to_numpy() == d.close).all()
prod = n.query("category == 'PRODUCTION' and sentiment == 'positive' and window == 'pre_open'")
p = prod.groupby(prod.tradable_from_bar.dt.normalize()).strength.max().reindex(d.date, fill_value=0)
p = p.reset_index(drop=True)
y = (d.close / d.open - 1) * 10000
yr = d.date.dt.year
ey = y - y.groupby(yr).transform("mean")
recent = yr >= 2025
price = h.close.to_numpy()
ret = (h.close / h.open - 1).to_numpy() * 10000
thu = h.weekday.eq("Thu").to_numpy()
start = np.flatnonzero(recent)[0] * 12
periods = {"2021-24": yr.between(2021, 2024), "2025": yr == 2025, "2026": yr == 2026,
           "2025-26": recent}
signals = {"BB": -1, "Dn3": -1, "RSI": 1}


def summarize(x):
    a = np.asarray(x)
    t = a.mean() * np.sqrt(len(a)) / a.std(ddof=1)
    return f"{len(a):3} obs, {a.mean():+7.2f} bp, t={t:+5.2f}"


def check_break():
    # Same five predictors as analyze.py, now with simple open-to-close returns.
    def present(cat, sign, window):
        rows = n[(n.category==cat)&(n.sentiment==sign)&(n.window==window)]
        return d.date.isin(rows.tradable_from_bar.dt.normalize())
    thursday = d.weekday.eq("Thu")
    absent = ~present("TRADE_POLICY","positive","after_close")
    macro = present("MACRO","negative","pre_open")
    up = (y.shift(1)>0)&(y.shift(2)>0)
    X = np.array([np.ones(len(y)), macro, thursday, thursday&absent, up, p>=.6],float).T
    def err(section):
        return np.linalg.lstsq(X[section], y.to_numpy()[section], rcond=None)[1][0]
    scores = {k: err(slice(0,k))+err(slice(k,None)) for k in range(200,len(y)-200)}
    for k in sorted(scores,key=scores.get)[:5]:
        print("Split",d.date.iloc[k].date(),"RSS", round(scores[k],1))
    for label, mask in periods.items():
        print(label,"negative macro",summarize(y[mask & macro]),
              "missing trade policy",summarize(y[mask & absent]),
              "missing policy on Thu", summarize(y[mask & absent & thursday]))
    print("Production by headline vs unique day, annual excess bp")
    for year in range(2021,2027):
        dates = prod.loc[prod.tradable_from_bar.dt.year==year,"tradable_from_bar"].dt.normalize()
        print(year, round(ey.set_axis(d.date).loc[dates].mean(),2),round(ey[(p>0)&(yr==year)].mean(),2))


def check_news():
    print(f"{len(n)} headlines, {len(prod)} production+ pre-open on {(p>0).sum()} days")
    first = (p > .5) & ~(p > .5).shift(fill_value=False)
    for label, mask in periods.items():
        active = mask & (p >= .6)
        print(label, "market", summarize(y[mask]), "last hour", summarize(ret[11::12][active]))
        for tag, cond in [(">.50",p>.5), (">=.60",p>=.6), ("gap", (p>.5)&(p<.6))]:
            print(tag, summarize(y[mask & cond]), "excess", summarize(ey[mask & cond]))
        print("prior raw", summarize(y.shift()[mask & (p>.5)]),
              "prior excess on first signals", summarize(ey.shift()[mask & first]))
        print(">=.60 after losses", summarize(y[active & y.shift().lt(0)]),
              "after gains/flat", summarize(y[active & y.shift().ge(0)]))
        tr = ret.reshape(-1,12)[mask & d.weekday.eq('Thu')]
        print("Thursday correlation", round(np.corrcoef(tr[:,:2].sum(1),tr[:,2:].sum(1))[0,1],3))
    for year in range(2021, 2027):
        print(year, "excess >=.60", summarize(ey[(yr==year)&(p>=.6)]))


def indicators(c, r):
    # All crossings are observed at the close. Wilder RSI seeded from 14 changes.
    delta = np.diff(c, prepend=c[0])
    def wilder(values):
        avg = np.zeros(len(values))
        avg[14] = values[1:15].mean()
        avg[15:] = lfilter([1/14], [1,-13/14], values[15:], zi=[avg[14]*13/14])[0]
        return avg
    gain, loss = wilder(delta.clip(0)), wilder((-delta).clip(0))
    rsi = 100 * gain / np.maximum(gain+loss, 1e-12)
    def roll(x):
        cum = np.cumsum(np.r_[0., x])
        return (cum[20:] - cum[:-20])/20
    mean = roll(c)
    bb = np.zeros(len(c))
    bb[19:] = (c[19:] - mean) / np.sqrt(np.maximum(roll(c*c) - mean**2, 1e-12))
    count = np.arange(1,len(c)+1)
    down = count - np.maximum.accumulate(count*(r >= 0))
    return -bb, down, rsi


def triggers(c, r, wide=False):
    bb, down, rsi = indicators(c, r)
    for name, values, cuts in [("BB",bb,(2.,1.5,2.5)),("Dn3",down,(3,2,4)),("RSI",rsi,(70,65,75))]:
        for t in cuts if wide else cuts[:1]:
            on = values >= t if name == "Dn3" else values > t
            yield name, t, np.flatnonzero(on[1:] & ~on[:-1]) + 1


def separate(indices, horizon):
    # Allow another entry exactly at the previous exit.
    kept = []
    for i in indices:
        if not kept or i >= kept[-1] + horizon:
            kept.append(i)
    return np.array(kept, dtype=int)


def check_technicals():
    for name, _, idx in triggers(price, ret):
        side = signals[name]
        idx = idx[(~thu[idx]) & (idx+6 < len(price))]
        for label, mask in periods.items():
            j = idx[mask.to_numpy()[idx//12]]
            j = j[mask.to_numpy()[(j+6)//12]]
            kept = separate(j,6)
            # Diagnostic only. Tomorrow's pre-open news cannot filter today's entry live.
            clean = kept[(p.to_numpy()[kept//12]<=.5) & (p.to_numpy()[(kept+6)//12]<=.5)]
            def pnl(i):
                ratio = price[i+6] / price[i]
                return (side * (ratio-1) - COST * (1+ratio)) * 10000
            print(name, label, "all gross", summarize(side*10000*(price[j+6]/price[j]-1)),
                  "separated net", summarize(pnl(kept)), "clean net", summarize(pnl(clean)))


def simulate(lo, hi, threshold=.60, early=False, extra=None, path=False):
    """One shared position. Production takes priority. Technical trades last six bars."""
    s = Strategy()
    lo, hi = lo*12, hi*12
    warm = max(0, lo-720)
    s.previous = h.open.iloc[warm]
    for i in range(warm, lo):
        s.close_bar(price[i], i%12==11)
    events = {}
    for name, _, idx in triggers(price,ret):
        if extra == name:
            events = {i:signals[name] for i in idx if not thu[i]}
    if extra == "demand":
        times = n.query("category == 'PHYSICAL_DEMAND' and sentiment == 'negative' and window == 'intraday'").tradable_from_bar
        first = times.groupby(times.dt.normalize()).min()
        events = {i-1:-1 for i in h.index[h.timestamp.isin(first)]}
    balance, pos, expiry = 1e6, 0, -1
    hourly = []
    target = 0
    strength = p.to_numpy()
    for i in range(lo,hi):
        initial = balance
        balance += pos * LOT_T * (price[i]-price[i-1])
        s.close_bar(price[i], i%12==11)
        if i == hi-1 or (early and i%12==10):
            target = 0
        elif i==lo or i%12==11:
            if strength[(i+1)//12] >= threshold:
                target = s.lots(price[i], balance)
                expiry = -1
            elif i>=expiry:
                target = 0
        elif i == expiry:
            target = 0
        if extra == "demand" and i in events and target == 0:
            target = s.lots(price[i], balance)
            expiry = i - i%12 + 11
        elif i in events and i>=expiry and target==0 and i+6<hi:
            target = -events[i] * s.lots(price[i], balance)
            expiry = i+6
        balance -= abs(target-pos) * LOT_T * price[i] * COST
        pos = target
        hourly.append(balance/initial-1)
    if path:
        return np.asarray(hourly)
    return balance/1e6-1, np.mean(hourly)/np.std(hourly,ddof=1)


def compare():
    bars, news = history()
    for label, mask in periods.items():
        lo, hi = np.flatnonzero(mask)[[0,-1]].tolist()
        ref = replay(bars,news,lo,hi+1)
        assert np.allclose(simulate(lo,hi+1), [ref["ret"],ref["sharpe"]])
        for name, kw in [("live",{}),(">.5",dict(threshold=.500001)),("early",dict(early=True)),("demand",dict(extra="demand")),
                         *((name,dict(extra=name)) for name in signals)]:
            gain, sr = simulate(lo,hi+1,**kw)
            print(f"{label:8} {name:6} {gain:+7.2%}  Sharpe {sr:+.5f}")


if __name__ == "__main__":
    check_break()
    check_news()
    check_technicals()
    compare()
