import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
X = pd.read_pickle("X.pkl"); h = pd.read_pickle("hourly.pkl")
y = X.y.values; N = len(y); ar = np.arange(N); day = ar // 12; hour = X.hour.values
edges = [0, 206] + [206 + 170 * k for k in range(1, 9)]; blk = np.searchsorted(edges, day, side="right") - 1
dclose = pd.Series(h.close.values).groupby(day).last(); dprev = dclose.shift(1)       # yesterday's close per day
ANN = np.sqrt(252 * 12)
def srb(pos, cost=2.5):
    tr = np.abs(np.diff(pos, prepend=0)); pnl = pos * y - tr * cost
    o = [pnl[blk == b].mean() / pnl[blk == b].std() * ANN for b in range(2, 9)]
    return " ".join(f"{v:5.2f}" for v in o) + f" | mean {np.mean(o):.2f} last3 {np.mean(o[-3:]):.2f} | lots-turnover/session {tr.sum() * 10 / (N / 2040):.0f}"
print("daily signal (known before today's open), position = -clip(z), quantized to 10 lots; SR per block b2..b8")
cands = {}
for n in (20, 40, 60, 90, 120, 180, 250): cands[f"mom{n}"] = (dprev / dprev.shift(n) - 1)
for n in (50, 100, 150, 200, 300): cands[f"sma{n}"] = (dprev / dprev.rolling(n).mean() - 1)
for n in (100, 200, 300): cands[f"ema{n}"] = (dprev / dprev.ewm(span=n, adjust=False).mean() - 1)
cands["level2000"] = np.log(dprev / 2000.0); cands["expmean"] = dprev / dprev.expanding(60).mean() - 1
for n in (120, 250): cands[f"rng{n}"] = (dprev - dprev.rolling(n).min()) / (dprev.rolling(n).max() - dprev.rolling(n).min()) - 0.5
for k, s in cands.items():
    v = s.values[day]; ok = np.isfinite(v); sc = np.nanpercentile(np.abs(v), 85)
    pos = np.where(ok, np.round(-np.clip(v / sc, -1, 1) * 10) / 10, 0)
    c = np.corrcoef(v[ok & (blk >= 2)], y[ok & (blk >= 2)])[0, 1] * np.sqrt((ok & (blk >= 2)).sum())
    print(f"{k:10s} t {c:6.2f} | {srb(pos)}")
print("where is the reversion realised? corr-t of mom60 with bar return by hour (blocks 2+):")
v = cands["mom60"].values[day]
print([round(np.corrcoef(v[(hour == hh) & (blk >= 2)], y[(hour == hh) & (blk >= 2)])[0, 1] * np.sqrt(((hour == hh) & (blk >= 2)).sum()), 1) for hh in range(8, 20)])
print("price path summary: yearly mean/min/max"); print(h.groupby(h.timestamp.dt.year).close.agg(["mean", "min", "max", "last"]).round(0).T)
print("last close", h.close.iloc[-1], "sma200d", dclose.rolling(200).mean().iloc[-1].round(0), "mom60 %", round((dclose.iloc[-1] / dclose.iloc[-61] - 1) * 100, 1), "sma60", dclose.rolling(60).mean().iloc[-1].round(0))
# variance ratio test for mean reversion at daily horizons
lr = np.log(dclose).diff().dropna().values
for q in (5, 20, 60, 120, 250):
    vr = np.var(np.add.reduceat(lr[: len(lr) // q * q], np.arange(0, len(lr) // q * q, q))) / (q * np.var(lr)); print(f"variance ratio q={q}: {vr:.2f}")
