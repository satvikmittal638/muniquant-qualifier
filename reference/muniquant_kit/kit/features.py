"""Shared feature builder: the same code computes features for research (whole history) and for the live bot
(history + live bars). Decision time = close of bar t-1; target = return of bar t (bps)."""
from __future__ import annotations
import numpy as np, pandas as pd

CATS = ["PRODUCTION", "TRADE_POLICY", "SUPPLY_DISRUPTION", "PHYSICAL_DEMAND", "INVENTORIES", "GEOPOLITICS",
        "ENERGY_COSTS", "ANALYST_RESEARCH", "MACRO"]
SENTS = ["positive", "negative"]
WINS = ["pre_open", "intraday", "after_close"]
WD = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def _rsi(c, n=14):
    d = np.diff(c, prepend=c[0]); up = np.maximum(d, 0); dn = np.maximum(-d, 0)
    au = pd.Series(up).ewm(alpha=1 / n, adjust=False).mean().values
    ad = pd.Series(dn).ewm(alpha=1 / n, adjust=False).mean().values
    return 100 - 100 / (1 + au / np.maximum(ad, 1e-12))


def _tech(c, pre):
    s = pd.Series(c); out = {}
    out[pre + "rsi14"] = _rsi(c, 14)
    out[pre + "rsi5"] = _rsi(c, 5)
    for n in (20, 50):
        m = s.rolling(n).mean(); sd = s.rolling(n).std(ddof=0)
        out[pre + f"bbz{n}"] = ((s - m) / sd.replace(0, np.nan)).values
    e12 = s.ewm(span=12, adjust=False).mean(); e26 = s.ewm(span=26, adjust=False).mean()
    line = e12 - e26; sig = line.ewm(span=9, adjust=False).mean()
    out[pre + "macd"] = (line / s * 1e4).values
    out[pre + "macdh"] = ((line - sig) / s * 1e4).values
    for n in (10, 50, 200):
        out[pre + f"sma{n}"] = ((s / s.rolling(n).mean() - 1) * 1e4).values
    for n in (1, 2, 3, 6, 12, 24, 60, 120):
        out[pre + f"mom{n}"] = ((s / s.shift(n) - 1) * 1e4).values
    lr = np.log(s).diff() * 1e4
    for n in (12, 60, 240):
        out[pre + f"vol{n}"] = lr.rolling(n).std().values
    return out


def build(ts: pd.DatetimeIndex, close: np.ndarray, first_open: float, news: pd.DataFrame) -> pd.DataFrame:
    """ts: bar starts (hourly 08..19). close: bar closes. news: columns tradable_from_bar (datetime), category,
    sentiment, window, strength. Returns one row per bar t: features known before bar t opens + target y (bps)."""
    N = len(close); ts = pd.DatetimeIndex(ts)
    prev = np.concatenate([[first_open], close[:-1]])
    y = (close / prev - 1) * 1e4
    F = {}
    hour = ts.hour.values; wd = ts.dayofweek.values
    F["hour"] = hour; F["wd"] = wd; F["wdhour"] = wd * 12 + (hour - 8)
    date = ts.normalize()
    dser = pd.Series(date)
    ym = dser.dt.year.values * 12 + dser.dt.month.values
    dayid = (dser != dser.shift()).cumsum().values - 1
    # trading day of month
    dd = pd.DataFrame({"dayid": dayid, "ym": ym}).drop_duplicates("dayid")
    dd["tdom"] = dd.groupby("ym").cumcount() + 1
    F["tdom"] = dd.set_index("dayid").tdom.reindex(dayid).values
    F["month"] = dser.dt.month.values
    # technicals on hourly closes, shifted by one bar (known at close of t-1)
    for k, v in _tech(prev, "h_").items():      # prev[t] = close[t-1] -> already aligned to decision time
        F[k] = v
    # intraday context
    df = pd.DataFrame({"dayid": dayid, "y": y, "prev": prev})
    dopen = df.groupby("dayid").prev.transform("first").values           # previous day's close
    F["day_sofar"] = (prev / dopen - 1) * 1e4                              # today's move up to decision time (0 at 08:00)
    ovn = df.groupby("dayid").y.transform("first").values
    F["ovn"] = np.where(hour > 8, ovn, 0.0)
    # daily technicals (known before today's 08:00 bar): daily closes up to yesterday
    dclose = df.assign(c=close).groupby("dayid").c.last().values
    dprev = np.concatenate([[first_open], dclose[:-1]])                    # yesterday's close for each day
    dt = _tech(dprev, "d_")
    for k, v in dt.items():
        F[k] = v[dayid]
    # news features
    cell = {(c, s, w): i for i, (c, s, w) in enumerate((c, s, w) for c in CATS for s in SENTS for w in WINS)}
    n0 = np.zeros((N, len(cell))); idx = pd.Series(np.arange(N), index=ts)
    if len(news):
        i0 = news.tradable_from_bar.map(idx)
        ok = i0.notna().values
        ii = i0[ok].astype(int).values
        cc = np.array([cell[k] for k in zip(news.category[ok], news.sentiment[ok], news.window[ok])])
        np.add.at(n0, (ii, cc), news.strength[ok].values.astype(float))
    names = [f"{c[:4]}_{s[:3]}_{w[:3]}" for c in CATS for s in SENTS for w in WINS]
    nd = pd.DataFrame(n0).groupby(dayid).cumsum().values - n0             # earlier today (age >= 1)
    for j, nm in enumerate(names):
        F["n0_" + nm] = n0[:, j]; F["nd_" + nm] = nd[:, j]
    # previous day totals per cat x sent
    tot = pd.DataFrame(n0).groupby(dayid).sum().values                     # per day
    cs = tot.reshape(len(tot), len(CATS), 2, 3).sum(axis=2 + 0 if False else 3)   # day x cat x sent
    cs = cs.reshape(len(tot), -1)
    yprev = np.vstack([np.zeros((1, cs.shape[1])), cs[:-1]])
    for j, (c, s) in enumerate((c, s) for c in CATS for s in SENTS):
        F[f"ny_{c[:4]}_{s[:3]}"] = yprev[dayid, j]
    X = pd.DataFrame(F, index=ts)
    X["y"] = y
    return X
