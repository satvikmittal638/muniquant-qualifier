import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); import features as FT
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
X = pd.read_pickle("X.pkl"); y = X.y.values; N = len(y); hour = X.hour.values; wd = X.wd.values
cs = np.concatenate([[0], np.cumsum(y)]); ar = np.arange(N)
fd = cs[np.minimum(ar + (20 - hour), N)] - cs[ar]
day = ar // 12; nd = N // 12
edges = [0, 206] + [206 + 170 * k for k in range(1, 9)]          # 206 + 8x170 = 1566
blk = np.searchsorted(edges, day, side="right") - 1
print("block start dates:", [str(X.index[e * 12].date()) for e in edges[:-1]])
def t(v): return v.mean() / v.std() * np.sqrt(len(v)) if len(v) > 5 and v.std() > 0 else 0.0
def per_block(mask, f):
    return [round(t(f[mask & (blk == b)]), 1) for b in range(9)], [round(f[mask & (blk == b)].mean(), 0) if (mask & (blk == b)).sum() else 0 for b in range(9)], [(mask & (blk == b)).sum() for b in range(9)]
print("--- per-block vol (bps/bar):", [round(y[blk == b].std(), 1) for b in range(9)])
print("--- per-block buy&hold t:", [round(t(y[blk == b]), 1) for b in range(9)])
print("--- ENER_pos_pre Fri day:", *per_block((X.n0_ENER_pos_pre.values > 0) & (wd == 4), fd))
print("--- SUPP_pos_aft Thu day:", *per_block((X.n0_SUPP_pos_aft.values > 0) & (wd == 3), fd))
for c in ["day_sofar", "ovn", "h_rsi14", "h_mom1", "d_mom60", "d_sma200", "d_bbz50"]:
    v = X[c].values; out = []
    for b in range(9):
        m = (blk == b) & np.isfinite(v) & ((hour > 8) if c in ("day_sofar", "ovn") else True)
        out.append(round(np.corrcoef(v[m], y[m])[0, 1] * np.sqrt(m.sum()), 1) if m.sum() > 50 else 0)
    print(f"--- corr-t per block {c}:", out)
# generic: every news cell x weekday(all/each), day-hold t per block
rows = []
ncols = [c for c in X.columns if c.startswith("n0_")]
for c in ncols:
    m = X[c].values > 0
    for w in [-1] + list(range(5)):
        mm = m & ((wd == w) if w >= 0 else True)
        if mm.sum() < 40: continue
        tb, mb, nb = per_block(mm, fd)
        rows.append((c[3:], FT.WD[w] if w >= 0 else "all", mm.sum(), round(t(fd[mm]), 1), *tb))
R = pd.DataFrame(rows, columns=["cell", "wd", "n", "t_all"] + [f"b{b}" for b in range(9)])
R["mx"] = R[[f"b{b}" for b in range(9)]].abs().max(axis=1)
print("=== cells with strongest single-block t (day hold)"); print(R.sort_values("mx", ascending=False).head(30).to_string())
print("=== strongest in LAST block (b8)"); print(R.reindex(R.b8.abs().sort_values(ascending=False).index).head(15).to_string())
# calendar: weekday day-return, and wd x hour, per block
print("=== weekday open-to-close t per block")
for w in range(5):
    m = (wd == w) & (hour == 8); print(FT.WD[w], *per_block(m, fd)[:2])
print("=== hour-of-day 1-bar t per block")
for hh in range(8, 20):
    print(hh, per_block(hour == hh, y)[0])
