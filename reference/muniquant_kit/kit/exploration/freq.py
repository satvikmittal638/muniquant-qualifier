import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1]); import features as FT
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500)
X = pd.read_pickle("X.pkl"); y = X.y.values; N = len(y); hour = X.hour.values; ar = np.arange(N); day = ar // 12
nd = N // 12; dret = y.reshape(nd, 12).sum(1); r8 = y.reshape(nd, 12)[:, 0]; rest = dret - r8
wd = X.wd.values.reshape(nd, 12)[:, 0]
edges = [0, 206] + [206 + 170 * k for k in range(1, 9)]; blk = np.searchsorted(edges, np.arange(nd), side="right") - 1
def t(v): return v.mean() / v.std() * np.sqrt(len(v)) if len(v) > 5 and v.std() > 0 else 0.0
# day-level news matrix: strength sums at the 08:00 bar (pre_open + after_close cells), and counts
names = [f"{c[:4]}_{s[:3]}_{w[:3]}" for c in FT.CATS for s in FT.SENTS for w in ("pre_open", "after_close")]
S = {nm: X["n0_" + nm].values.reshape(nd, 12)[:, 0] for nm in names}
freq = [nm for nm in names if (S[nm] > 0).sum() > 800]
print("frequent overnight cells:", [(nm, int((S[nm] > 0).sum())) for nm in freq])
print("\n=== per weekday, per block: t of day return when cell present (frequent overnight cells)")
for nm in freq:
    for w in range(5):
        m = (S[nm] > 0) & (wd == w)
        tb = [t(dret[m & (blk == b)]) for b in range(9)]
        if max(abs(v) for v in tb) > 3.0 or abs(t(dret[m])) > 3: print(f"  {nm:14s} {FT.WD[w]} n={m.sum():3d} all {t(dret[m]):5.1f} | " + " ".join(f"{v:5.1f}" for v in tb))
print("\n=== absent vs present on the rule weekdays (mean day bps), early blocks 0-5 vs late 6-8")
for nm, w in (("ENER_pos_pre", 4), ("SUPP_pos_aft", 3)):
    for lab, mb in (("early", blk <= 5), ("late", blk >= 6)):
        p = (S[nm] > 0) & (wd == w) & mb; a = (S[nm] == 0) & (wd == w) & mb
        print(f"  {nm} {FT.WD[w]} {lab}: present n={p.sum()} mean {dret[p].mean():6.1f} (08:00 bar {r8[p].mean():5.1f}, rest {rest[p].mean():6.1f}) | absent n={a.sum()} mean {dret[a].mean():6.1f}")
        if lab == "early":
            s = S[nm][p]; q = pd.qcut(s, 4, labels=False); print("     by strength quartile: ", [f"{s[q == k].mean():.2f}:{dret[p][q == k].mean():.0f}" for k in range(4)], "corr", round(np.corrcoef(s, dret[p])[0, 1], 2))
            # intraday profile on event days
            prof = y.reshape(nd, 12)[p].mean(0); print("     hourly profile (bps):", np.round(prof, 1))
print("\n=== regression of day return on all overnight cell strengths, per weekday (early blocks 0-5): top |t|")
import numpy.linalg as la
rows = []
for w in range(5):
    for lab, mb in (("early", blk <= 5), ("late", blk >= 6)):
        m = (wd == w) & mb; A = np.column_stack([S[nm][m] for nm in names] + [np.ones(m.sum())]); b = dret[m]
        coef, *_ = la.lstsq(A, b, rcond=None); res = b - A @ coef; s2 = res.var() * len(b) / (len(b) - A.shape[1]); cov = s2 * la.pinv(A.T @ A); tt = coef / np.sqrt(np.diag(cov))
        for j, nm in enumerate(names):
            if abs(tt[j]) > 2.8: rows.append((FT.WD[w], lab, nm, round(coef[j], 0), round(tt[j], 1), int((S[nm][m] > 0).sum())))
print(pd.DataFrame(rows, columns=["wd", "period", "cell", "bps_per_unit_strength", "t", "n"]).to_string())
print("\n=== when exactly did the two rules stop? cumulative rule P&L (bps) by half-year")
dates = X.index.values.reshape(nd, 12)[:, 0]
for nm, w, d in (("ENER_pos_pre", 4, 1), ("SUPP_pos_aft", 3, -1)):
    m = (S[nm] > 0) & (wd == w); s = pd.Series(d * dret[m], index=pd.DatetimeIndex(dates[m]))
    print(" ", nm, s.groupby([s.index.year, (s.index.month - 1) // 3 + 1]).mean().round(0).to_dict())
