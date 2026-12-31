import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
X = pd.read_pickle("X.pkl"); y = X.y.values; N = len(y); nd = N // 12; day = np.arange(N) // 12
edges = [0, 206] + [206 + 170 * k for k in range(1, 9)]; blk = np.searchsorted(edges, day, side="right") - 1; ANN = np.sqrt(252 * 12)
px = (X.h_mom1 * 0).values  # placeholder
z = np.nanmean(np.vstack([(X.d_mom60 / 1548).values, (X.d_sma200 / 1479).values]), axis=0)
mr = np.where(np.isfinite(z), -np.clip(z, -1, 1), 0.0)
pres = (X.n0_INVE_neg_pre.values + X.nd_INVE_neg_pre.values) > 0
anyp = pres | ((X.n0_INVE_pos_pre.values + X.nd_INVE_pos_pre.values) > 0)
def stats(lots, label, lotval=0.0434, cost=2.5):
    pos = lots * lotval                       # fraction of equity (1 lot ~ 4.3 % at 1736)
    tr = np.abs(np.diff(pos, prepend=0)); pnl = pos * y - tr * cost
    o = [pnl[blk == b].mean() / pnl[blk == b].std() * ANN for b in range(2, 9)]
    sign = np.sign(lots); flips = (np.diff(sign[blk == 8]) != 0).sum()
    print(f"{label:44s} " + " ".join(f"{v:5.2f}" for v in o) + f" | mean {np.mean(o):.2f} last3 {np.mean(o[-3:]):.2f} min {np.min(o):.2f} | ret/session {pnl[blk >= 2].sum() / 7 / 100:.1f}% sign-changes(b8) {flips}")
print("SR per block b2..b8 (b2-b5 contain the old rules' regime; only MR + INV traded here)")
stats(np.round(mr * 10), "MR only (10 lots)")
for a, b in ((5, -10), (4, -8), (6, -6), (8, -8), (3, -6)):
    inv = np.where(pres, a, b).astype(float)
    stats(inv, f"INV only (+{a}/{b})")
    for m in (6, 10):
        stats(np.clip(np.round(mr * m) + inv, -18, 18), f"MR {m} + INV (+{a}/{b})")
inv3 = np.where(pres, 5, np.where(anyp, -8, -12)).astype(float)
stats(np.clip(np.round(mr * 8) + inv3, -18, 18), "MR 8 + INV 3-level (+5/-8/-12)")
