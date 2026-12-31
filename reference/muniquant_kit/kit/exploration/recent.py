import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1]); import features as FT
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
X = pd.read_pickle("X.pkl"); y = X.y.values; N = len(y); hour = X.hour.values; wd = X.wd.values; ar = np.arange(N); day = ar // 12
cs = np.concatenate([[0], np.cumsum(y)]); fd = cs[np.minimum(ar + (20 - hour), N)] - cs[ar]
f3 = cs[np.minimum(ar + 3, N)] - cs[ar]
edges = [0, 206] + [206 + 170 * k for k in range(1, 9)]; blk = np.searchsorted(edges, day, side="right") - 1
def t(v): return v.mean() / v.std() * np.sqrt(len(v)) if len(v) > 5 and v.std() > 0 else 0.0
R6 = blk >= 6
print("=== recent regime (blocks 6-8, %d bars): continuous features corr-t with next bar, per block" % R6.sum())
rows = []
for c in X.columns:
    if c.startswith(("n0_", "nd_", "ny_")) or c in ("y", "hour", "wd", "wdhour", "month"): continue
    v = X[c].values; out = []
    for b in (6, 7, 8):
        m = (blk == b) & np.isfinite(v); out.append(np.corrcoef(v[m], y[m])[0, 1] * np.sqrt(m.sum()))
    m = R6 & np.isfinite(v); rows.append((c, np.corrcoef(v[m], y[m])[0, 1] * np.sqrt(m.sum()), *out))
T = pd.DataFrame(rows, columns=["feat", "t678", "b6", "b7", "b8"]); print(T.reindex(T.t678.abs().sort_values(ascending=False).index).head(14).round(2).to_string())
print("=== recent: news cells (any wd / each wd), 1-bar / 3-bar / day t-stats in blocks 6-8, and per block day-t")
rows = []
for c in [c for c in X.columns if c.startswith("n0_")]:
    m0 = (X[c].values > 0) & R6
    for w in [-1] + list(range(5)):
        m = m0 & ((wd == w) if w >= 0 else True)
        if m.sum() < 20: continue
        rows.append((c[3:], FT.WD[w] if w >= 0 else "all", m.sum(), t(y[m]), t(f3[m]), t(fd[m]), fd[m].mean(), *[t(fd[m & (blk == b)]) for b in (6, 7, 8)]))
R = pd.DataFrame(rows, columns=["cell", "wd", "n", "t1", "t3", "tday", "mday", "b6", "b7", "b8"]); R["mx"] = R[["t1", "t3", "tday"]].abs().max(axis=1)
print(len(R) * 3, "tests"); print(R.sort_values("mx", ascending=False).head(16).round(1).to_string())
print("=== recent: news strength-signed regressions per category (signed strength at age0 -> 1-bar, day)")
for c in FT.CATS:
    for w in FT.WINS:
        sp = X[f"n0_{c[:4]}_pos_{w[:3]}"].values; sn = X[f"n0_{c[:4]}_neg_{w[:3]}"].values; v = sp - sn; m = R6 & ((sp + sn) > 0)
        if m.sum() < 30: continue
        r1 = np.corrcoef(v[m], y[m])[0, 1] * np.sqrt(m.sum()); rd = np.corrcoef(v[m], fd[m])[0, 1] * np.sqrt(m.sum())
        me = (X[f"n0_{c[:4]}_pos_{w[:3]}"].values > 0) | (X[f"n0_{c[:4]}_neg_{w[:3]}"].values > 0)
        early = (blk < 6) & me; r1e = np.corrcoef(v[early], y[early])[0, 1] * np.sqrt(early.sum()); rde = np.corrcoef(v[early], fd[early])[0, 1] * np.sqrt(early.sum())
        if max(abs(r1), abs(rd), abs(r1e), abs(rde)) > 2.2: print(f"  {c:18s} {w:11s} n={m.sum():4d} recent t1 {r1:5.1f} tday {rd:5.1f} | early t1 {r1e:5.1f} tday {rde:5.1f}")
print("=== recent: calendar")
for nm, key in (("wd open-close", None),):
    for w in range(5):
        m = (wd == w) & (hour == 8); print("  ", FT.WD[w], "day t per block 6,7,8:", [round(t(fd[m & (blk == b)]), 1) for b in (6, 7, 8)], "all678", round(t(fd[m & R6]), 1))
rows = []
for w in range(5):
    for hh in range(8, 20):
        m = (wd == w) & (hour == hh) & R6; rows.append((FT.WD[w], hh, y[m].mean(), t(y[m]), *[t(y[m & (blk == b)]) for b in (6, 7, 8)]))
C = pd.DataFrame(rows, columns=["wd", "hour", "mean", "t", "b6", "b7", "b8"]); print(C.reindex(C.t.abs().sort_values(ascending=False).index).head(8).round(1).to_string())
print("  hour-of-day t (678):", [round(t(y[(hour == hh) & R6]), 1) for hh in range(8, 20)])
tdom = X.tdom.values
print("  tdom day-ret t (678):", [(k, round(t(fd[(tdom == k) & (hour == 8) & R6]), 1)) for k in range(1, 23)])
# vol clustering / vol-conditional mean, autocorr by block
print("=== autocorr lag1 hourly per block:", [round(np.corrcoef(y[blk == b][1:], y[blk == b][:-1])[0, 1], 3) for b in range(9)])
dr = pd.Series(y).groupby(day).sum().values; db = np.searchsorted(edges, np.arange(len(dr)), side="right") - 1
print("=== daily autocorr lag1 per block:", [round(np.corrcoef(dr[db == b][1:], dr[db == b][:-1])[0, 1], 2) for b in range(9)])
print("=== |r| autocorr lag1 per block:", [round(np.corrcoef(np.abs(y[blk == b][1:]), np.abs(y[blk == b][:-1]))[0, 1], 2) for b in range(9)])
# overnight bar vs news sentiment balance
nb = sum(X[c].values for c in X.columns if c.startswith("n0_") and "_pos_" in c) - sum(X[c].values for c in X.columns if c.startswith("n0_") and "_neg_" in c)
for b in range(9):
    m = (blk == b) & (hour == 8); m2 = (blk == b) & (hour > 8)
    print(f"  b{b}: corr(net sentiment-strength, bar ret): 08:00 bars {np.corrcoef(nb[m], y[m])[0,1]:+.3f}  intraday bars {np.corrcoef(nb[m2], y[m2])[0,1]:+.3f}")
