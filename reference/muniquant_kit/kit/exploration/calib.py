import sys, numpy as np, pandas as pd
X = pd.read_pickle("X.pkl"); y = X.y.values; N = len(y); ar = np.arange(N); day = ar // 12
edges = [0, 206] + [206 + 170 * k for k in range(1, 9)]; blk = np.searchsorted(edges, day, side="right") - 1
ANN = np.sqrt(252 * 12)
def sr(pos, cost=2.5):   # pos[t] held during bar t (fraction of equity, |pos|<=1)
    tr = np.abs(np.diff(pos, prepend=0)); pnl = pos * y - tr * cost
    out = []
    for b in range(1, 9):
        m = blk == b; p = pnl[m]; out.append(p.mean() / p.std() * ANN if p.std() > 0 else 0)
    return np.round(out, 2), round(np.mean(out), 2), round(tr.sum() / (N / 2040), 1)
for c in ["d_sma200", "d_sma50", "d_mom60", "d_mom120", "d_bbz50", "d_macd"]:
    v = X[c].values; ok = np.isfinite(v)
    beta = np.polyfit(v[ok], y[ok], 1)[0]
    print(f"{c}: beta {beta:.5f} bps/bar per unit; sd(x) {np.nanstd(v):.1f}; pct |x| 50/90: {np.nanpercentile(np.abs(v),50):.0f}/{np.nanpercentile(np.abs(v),90):.0f}")
    for scale in (np.nanpercentile(np.abs(v), 50), np.nanpercentile(np.abs(v), 90)):
        pos = np.where(ok, -np.clip(v / scale, -1, 1), 0)
        pos_q = np.round(pos * 10) / 10
        print("   linear clip@%.0f  SR/block %s mean %s turnover/session %s" % (scale, *sr(pos_q)))
    pos = np.where(ok, -np.sign(v), 0); print("   sign            SR/block %s mean %s turnover/session %s" % sr(pos))
# combo z of sma200 & mom60
z = (X.d_sma200 / X.d_sma200.std() + X.d_mom60 / X.d_mom60.std() + X.d_bbz50 / X.d_bbz50.std()).values / 3
ok = np.isfinite(z)
for s in (0.5, 1.0):
    pos = np.where(ok, -np.clip(z / s, -1, 1), 0); print("combo clip@%.1f SR/block %s mean %s turnover %s" % (s, *sr(np.round(pos * 10) / 10)))
# legacy rules, per block
fri = ((X.n0_ENER_pos_pre.values + X.nd_ENER_pos_pre.values) > 0) & (X.wd.values == 4)
thu = ((X.n0_SUPP_pos_aft.values + X.nd_SUPP_pos_aft.values) > 0) & (X.wd.values == 3)
pos = fri * 1.0 - thu * 1.0; print("legacy news rules SR/block %s mean %s turnover %s" % sr(pos))
mom = np.where(X.hour.values > 8, np.sign(X.day_sofar.values), 0); print("intraday mom sign SR/block %s mean %s turnover %s" % sr(mom))
print("day ret sd on event days (bps):", pd.Series(y).groupby(day).sum().std())
