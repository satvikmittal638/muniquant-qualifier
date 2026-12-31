import sys, time, numpy as np, pandas as pd
from itertools import product
sys.path.insert(0, sys.argv[2])
import features as FT
D = sys.argv[1]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
h = pd.read_csv(D + "/prices_hourly.csv", parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
n = pd.read_csv(D + "/news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)
t0 = time.time()
X = FT.build(pd.DatetimeIndex(h.timestamp), h.close.values.astype(float), float(h.open.iloc[0]), n)
X.to_pickle("X.pkl"); print("features", X.shape, "%.1fs" % (time.time() - t0))
y = X.y.values; N = len(y)
cs = np.concatenate([[0], np.cumsum(y)])
hour = X.hour.values; wd = X.wd.values
# bars to end of day (inclusive of bar t): 20 - hour
eod = np.arange(N) + (20 - hour)
f1 = y; fd = cs[np.minimum(eod, N)] - cs[np.arange(N)]          # hold to day close
f3 = cs[np.minimum(np.arange(N) + 3, N)] - cs[np.arange(N)]
f24 = cs[np.minimum(np.arange(N) + 24, N)] - cs[np.arange(N)]
late = np.arange(N) >= N - 340 * 12
def t(v): 
    return v.mean() / v.std() * np.sqrt(len(v)) if len(v) > 5 and v.std() > 0 else 0.0
rows = []
ncols = [c for c in X.columns if c.startswith("n0_")]
for c in ncols:
    m = X[c].values > 0
    for w in list(range(5)) + [-1]:
        mm = m & ((wd == w) if w >= 0 else True)
        if mm.sum() < 25: continue
        for hi in (False, True):
            m2 = mm & ((X[c].values > 0.5) if hi else True)
            if m2.sum() < 25: continue
            rows.append((c, FT.WD[w] if w >= 0 else "all", "s>.5" if hi else "any", m2.sum(), f1[m2].mean(), t(f1[m2]), f3[m2].mean(), t(f3[m2]), fd[m2].mean(), t(fd[m2]), f24[m2].mean(), t(f24[m2]), t(fd[m2 & late]), t(fd[m2 & ~late])))
R = pd.DataFrame(rows, columns=["cell", "wd", "str", "n", "m1", "t1", "m3", "t3", "mday", "tday", "m24", "t24", "tday_late", "tday_early"])
R["tmax"] = R[["t1", "t3", "tday", "t24"]].abs().max(axis=1)
print("=== news cells (age0) sorted by max |t| ; tests:", len(R) * 4)
print(R.sort_values("tmax", ascending=False).head(40).round(1).to_string())
# strength-weighted regression per cat (sign*strength) contemporaneous check
print("=== calendar wd x hour 1-bar, top |t|")
rows = []
for w, hh in product(range(5), range(8, 20)):
    m = (wd == w) & (hour == hh); rows.append((FT.WD[w], hh, m.sum(), y[m].mean(), t(y[m]), t(y[m & late]), t(y[m & ~late])))
C = pd.DataFrame(rows, columns=["wd", "hour", "n", "mean", "t", "t_late", "t_early"]); print(C.reindex(C.t.abs().sort_values(ascending=False).index).head(10).round(2).to_string())
print("=== technical / continuous features: corr with next-bar y, t-stat, and quintile means")
rows = []
for c in X.columns:
    if c.startswith(("n0_", "nd_", "ny_")) or c in ("y", "hour", "wd", "wdhour", "month"): continue
    v = X[c].values; ok = np.isfinite(v)
    if ok.sum() < 1000: continue
    rho = np.corrcoef(v[ok], y[ok])[0, 1]
    q = pd.qcut(v[ok], 5, labels=False, duplicates="drop"); qm = pd.Series(y[ok]).groupby(q).mean().values
    rho_l = np.corrcoef(v[ok & late], y[ok & late])[0, 1]
    rows.append((c, rho, rho * np.sqrt(ok.sum()), rho_l * np.sqrt((ok & late).sum()), *np.round(qm, 2)[:5]))
T = pd.DataFrame(rows).rename(columns={0: "feat", 1: "rho", 2: "t", 3: "t_late"})
print(T.reindex(T.t.abs().sort_values(ascending=False).index).head(30).round(3).to_string())
