import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1]); import features as FT
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500)
X = pd.read_pickle("X.pkl"); y = X.y.values; N = len(y); nd = N // 12
Y = y.reshape(nd, 12); dret = Y.sum(1); wd = X.wd.values.reshape(nd, 12)[:, 0]
edges = [0, 206] + [206 + 170 * k for k in range(1, 9)]; blk = np.searchsorted(edges, np.arange(nd), side="right") - 1
late = blk >= 6; early = blk <= 5
def welch(a, b):
    if len(a) < 4 or len(b) < 4: return 0.0
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
# day-level presence: overnight cells (at 08:00 bar) and combos
cells = {}
for c in FT.CATS:
    for s in FT.SENTS:
        for w in ("pre_open", "after_close"):
            cells[f"{c[:4]}_{s[:3]}_{w[:3]}"] = X[f"n0_{c[:4]}_{s[:3]}_{w[:3]}"].values.reshape(nd, 12)[:, 0] > 0
        cells[f"{c[:4]}_{s[:3]}_ovn"] = cells[f"{c[:4]}_{s[:3]}_pre"] | cells[f"{c[:4]}_{s[:3]}_aft"]
    cells[f"{c[:4]}_any_ovn"] = cells[f"{c[:4]}_pos_ovn"] | cells[f"{c[:4]}_neg_ovn"]
    for w in ("pre", "aft"): cells[f"{c[:4]}_any_{w}"] = cells[f"{c[:4]}_pos_{w}"] | cells[f"{c[:4]}_neg_{w}"]
# previous-day intraday presence too (known before the open)
for c in FT.CATS:
    for s in FT.SENTS:
        v = (X[f"n0_{c[:4]}_{s[:3]}_int"].values.reshape(nd, 12).sum(1) > 0)
        cells[f"{c[:4]}_{s[:3]}_prevday_int"] = np.concatenate([[False], v[:-1]])
def scan(mask, label, top=14, thr=0.0):
    rows = []
    for nm, p in cells.items():
        for w in list(range(5)) + [-1]:
            m = mask & ((wd == w) if w >= 0 else True)
            a = dret[m & p]; b = dret[m & ~p]
            if len(a) < 6 or len(b) < 6: continue
            rows.append((nm, FT.WD[w] if w >= 0 else "all", len(a), len(b), a.mean(), b.mean(), welch(a, b), *[welch(dret[m & p & (blk == k)], dret[m & ~p & (blk == k)]) for k in sorted(set(blk[mask]))]))
    R = pd.DataFrame(rows, columns=["cell", "wd", "n_pres", "n_abs", "mean_pres", "mean_abs", "t"] + [f"b{k}" for k in sorted(set(blk[mask]))])
    print(f"=== {label}: {len(R)} tests; top by |t| (present minus absent, day return bps)")
    print(R.reindex(R.t.abs().sort_values(ascending=False).index).head(top).round(1).to_string())
    return R
scan(early, "EARLY blocks 0-5 (validation of the method)", top=8)
scan(late, "LATE blocks 6-8 (2025-01 .. 2026-12)", top=18)
scan(blk == 8, "LAST block only", top=10)
