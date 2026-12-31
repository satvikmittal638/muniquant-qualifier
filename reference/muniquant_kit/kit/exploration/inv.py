import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
X = pd.read_pickle("X.pkl"); y = X.y.values; N = len(y); nd = N // 12
Y = y.reshape(nd, 12); dret = Y.sum(1); wd = X.wd.values.reshape(nd, 12)[:, 0]
edges = [0, 206] + [206 + 170 * k for k in range(1, 9)]; blk = np.searchsorted(edges, np.arange(nd), side="right") - 1
g = lambda nm: X["n0_" + nm].values.reshape(nd, 12)[:, 0]
neg, pos = g("INVE_neg_pre"), g("INVE_pos_pre"); nega = g("INVE_neg_aft")
p = neg > 0
print("INVE_neg_pre present %.2f of days" % p.mean())
print("hourly profile present:", np.round(Y[p].mean(0), 1)); print("hourly profile absent :", np.round(Y[~p].mean(0), 1))
print("contrast by weekday (present, absent, n):", [(w, round(dret[p & (wd == w)].mean(), 0), round(dret[~p & (wd == w)].mean(), 0)) for w in range(5)])
print("2x2 neg_pre x pos_pre mean day ret / n:")
for a in (True, False):
    for b in (True, False):
        m = (p == a) & ((pos > 0) == b); print(f"   neg_pre={a} pos_pre={b}: {dret[m].mean():6.1f} n={m.sum()}  first3bars {Y[m][:, :3].sum(1).mean():5.1f}")
s = neg[p]; q = pd.qcut(s, 4, labels=False); print("by strength quartile of neg_pre:", [f"{s[q == k].mean():.2f}:{dret[p][q == k].mean():.0f}" for k in range(4)])
print("net strength (neg - pos) quintiles -> day ret:"); v = neg - pos; q = pd.qcut(v, 5, labels=False, duplicates="drop"); print([f"{v[q == k].mean():+.2f}:{dret[q == k].mean():.0f}" for k in sorted(set(q))])
ANN = np.sqrt(252 * 12)
def sr_blocks(posd, hold_bars=12, cost=2.5):
    P = np.zeros((nd, 12)); P[:, :hold_bars] = posd[:, None]; pf = P.reshape(-1)
    tr = np.abs(np.diff(pf, prepend=0)); pnl = pf * y - tr * cost; bb = np.repeat(blk, 12)
    o = [pnl[bb == k].mean() / pnl[bb == k].std() * ANN for k in range(9)]
    return " ".join(f"{v:5.2f}" for v in o) + f" | mean {np.mean(o):.2f} last3 {np.mean(o[-3:]):.2f}"
print("strategy: +1 if neg_pre present else -1, hold N bars from the open:")
for hb in (1, 3, 6, 12): print(f"   hold {hb:2d}: {sr_blocks(np.where(p, 1.0, -1.0), hb)}")
print("strategy: Kelly-ish sizes (present +0.4, absent -1):"); 
for hb in (6, 12): print(f"   hold {hb:2d}: {sr_blocks(np.where(p, 0.45, -1.0), hb)}")
print("only short when absent:"); print("   hold 12:", sr_blocks(np.where(p, 0.0, -1.0), 12)); print("only long when present:"); print("   hold 12:", sr_blocks(np.where(p, 1.0, 0.0), 12))
# any INVE pre-open at all
anyp = (neg > 0) | (pos > 0); print("any INVE pre: present %.0f absent %.0f (n abs %d); per block absent mean:" % (dret[anyp].mean(), dret[~anyp].mean(), (~anyp).sum()), [round(dret[~anyp & (blk == k)].mean(), 0) for k in range(9)])
print("neg_pre absent mean per block:", [round(dret[~p & (blk == k)].mean(), 0) for k in range(9)], " present:", [round(dret[p & (blk == k)].mean(), 0) for k in range(9)])
