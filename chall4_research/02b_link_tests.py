"""Quick DEV-only test of real-world headline linkage mechanisms vs simple additive sums.
Strictly uses first 16,752 hourly bars (1,396 days).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = (Path(__file__).resolve().parents[1] / "practice_chall/muniquant_qualifier_history 4")
DEV_N, DEV_DAYS = 16752, 1396

h = pd.read_csv(DATA_DIR / "prices_hourly.csv", nrows=DEV_N, parse_dates=["timestamp", "bar_end"])
d = pd.read_csv(DATA_DIR / "prices_daily.csv", nrows=DEV_DAYS, parse_dates=["date"])
n_raw = pd.read_csv(DATA_DIR / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
n = n_raw[(n_raw["tradable_from_bar"] <= h["timestamp"].iloc[-1]) & (n_raw["timestamp"] <= h["bar_end"].iloc[-1])].copy()
del n_raw

bmap = {ts: i for i, ts in enumerate(h["timestamp"])}
n["bar_idx"] = n["tradable_from_bar"].map(bmap).astype(int)
n["day_idx"] = n["bar_idx"] // 12
n["sgn"] = np.where(n["sentiment"] == "positive", 1.0, -1.0)
n["wsgn"] = n["sgn"] * n["strength"]
r_d = (d["close"].values / d["open"].values - 1.0) * 1e4
yrs = d["date"].dt.year.values

def g(cat, win, sgn_filter=None, col="sgn"):
    sub = n[(n["category"] == cat) & (n["window"] == win)]
    if sgn_filter is not None:
        sub = sub[sub["sgn"] == sgn_filter]
    return sub.groupby("day_idx")[col].sum().reindex(range(DEV_DAYS), fill_value=0.0).values

def gc(cat, win, sgn_filter=None):
    sub = n[(n["category"] == cat) & (n["window"] == win)]
    if sgn_filter is not None:
        sub = sub[sub["sgn"] == sgn_filter]
    return sub.groupby("day_idx").size().reindex(range(DEV_DAYS), fill_value=0).values

ene_po, ene_ac, ene_in = g("ENERGY_COSTS", "pre_open"), g("ENERGY_COSTS", "after_close"), g("ENERGY_COSTS", "intraday")
sup_po, sup_ac, sup_in = g("SUPPLY_DISRUPTION", "pre_open"), g("SUPPLY_DISRUPTION", "after_close"), g("SUPPLY_DISRUPTION", "intraday")
inv_po, inv_ac, inv_in = g("INVENTORIES", "pre_open"), g("INVENTORIES", "after_close"), g("INVENTORIES", "intraday")

# Also counts by sign!
ene_po_p, ene_po_n = gc("ENERGY_COSTS", "pre_open", 1), gc("ENERGY_COSTS", "pre_open", -1)
sup_ac_p, sup_ac_n = gc("SUPPLY_DISRUPTION", "after_close", 1), gc("SUPPLY_DISRUPTION", "after_close", -1)
inv_po_p, inv_po_n = gc("INVENTORIES", "pre_open", 1), gc("INVENTORIES", "pre_open", -1)
inv_ac_p, inv_ac_n = gc("INVENTORIES", "after_close", 1), gc("INVENTORIES", "after_close", -1)
ene_ac_p, ene_ac_n = gc("ENERGY_COSTS", "after_close", 1), gc("ENERGY_COSTS", "after_close", -1)
sup_po_p, sup_po_n = gc("SUPPLY_DISRUPTION", "pre_open", 1), gc("SUPPLY_DISRUPTION", "pre_open", -1)

# 1. Separate OLS of r_d on ALL 18 opening (cat,win) pos/neg counts for core 3!
print("=== 1. OLS OF DAY RETURN (bp) ON CORE-3 OPENING POS/NEG COUNTS ===")
cols = ["ene_po+", "ene_po-", "ene_ac+", "ene_ac-", "sup_ac+", "sup_ac-", "sup_po+", "sup_po-", "inv_po+", "inv_po-", "inv_ac+", "inv_ac-"]
X = np.column_stack([np.ones(DEV_DAYS), ene_po_p, ene_po_n, ene_ac_p, ene_ac_n, sup_ac_p, sup_ac_n, sup_po_p, sup_po_n, inv_po_p, inv_po_n, inv_ac_p, inv_ac_n])
beta, *_ = np.linalg.lstsq(X, r_d, rcond=None)
resid = r_d - X @ beta
s2 = np.sum(resid**2) / (DEV_DAYS - X.shape[1])
se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
print(f"  Intercept={beta[0]:+.2f}bp (t={beta[0]/se[0]:+.2f}) | R2={1 - np.var(resid)/np.var(r_d):.4f}")
for nm, b, s in zip(cols, beta[1:], se[1:]):
    print(f"  {nm:9s}: {b:+6.2f}bp  SE={s:5.2f}  t={b/s:+.2f}")

# 2. Check surprise/deviation from base rate!
print("\n=== 2. SURPRISE CHECK: IS (pos_cnt - p*tot_cnt) BETTER OR EQUAL, AND CHECK COUNT EFFECT ===")
# Compare ALL-9 categories at opening!
all_cats = sorted(n["category"].unique())
Xo = [np.ones(DEV_DAYS)]
onames = []
for cat in all_cats:
    for win in ["after_close", "pre_open"]:
        Xo.append(g(cat, win))
        onames.append(f"{cat[:4]}_{win[:2]}")
Xo = np.column_stack(Xo)
bo, *_ = np.linalg.lstsq(Xo, r_d, rcond=None)
ro = r_d - Xo @ bo
seo = np.sqrt(np.diag((np.sum(ro**2)/(DEV_DAYS-Xo.shape[1])) * np.linalg.inv(Xo.T @ Xo)))
print(f"  All 18 opening signed-sum R2={1 - np.var(ro)/np.var(r_d):.4f}")
for nm, b, s in sorted(zip(onames, bo[1:], seo[1:]), key=lambda z: -abs(z[1]/z[2])):
    if abs(b/s) >= 1.5:
        print(f"    {nm:10s}: {b:+6.2f}bp  t={b/s:+.2f}")

# 3. Test REAL nonlinear / interaction / contradiction / sequence terms on RESIDUAL of additive model!
print("\n=== 3. INTERACTION / NONLINEAR / SEQUENCE TEST (vs ADDITIVE CORE-3 RESIDUAL) ===")
tests = {
    "ENE_po * (-SUP_ac) [confirm]": ene_po * (-sup_ac),
    "abs(ENE_po + SUP_ac) [contradict]": np.abs(ene_po + sup_ac),
    "sign_agree(ENE_po, -SUP_ac)": (np.sign(ene_po) * np.sign(-sup_ac)),
    "ENE_po * (-INV_po) [tightness]": ene_po * (-inv_po),
    "(-SUP_ac) * (-INV_po) [deficit]": (-sup_ac) * (-inv_po),
    "ENE_po * INV_ac [ac-po seq]": ene_po * inv_ac,
    "ENE_po * ENE_ac [same-cat seq]": ene_po * ene_ac,
    "SUP_ac * SUP_po [same-cat seq]": sup_ac * sup_po,
    "INV_ac * INV_po [same-cat seq]": inv_ac * inv_po,
    "ene_po_p * ene_po_n [within-cat clash]": ene_po_p * ene_po_n,
    "sup_ac_p * sup_ac_n [within-cat clash]": sup_ac_p * sup_ac_n,
    "ene_ac_n * (ene_po > 0) [rare clash]": (ene_ac_n > 0) * (ene_po > 0),
    "inv_ac_p * (inv_po < 0) [rare confirm]": (inv_ac_p > 0) * (inv_po < 0),
    "inv_ac_p * (ene_po > 0)": (inv_ac_p > 0) * (ene_po > 0),
    "sup_po_n * (sup_ac < 0)": (sup_po_n > 0) * (sup_ac < 0),
    "prev_ENE_po -> today": np.r_[0.0, ene_po[:-1]],
    "prev_SUP_ac -> today": np.r_[0.0, sup_ac[:-1]],
    "prev_INV_in -> today": np.r_[0.0, inv_in[:-1]],
    "prev_ENE_in -> today": np.r_[0.0, ene_in[:-1]],
    "prev_SUP_in -> today": np.r_[0.0, sup_in[:-1]],
    "all_prev_core_in -> today": np.r_[0.0, (ene_in - sup_in - inv_in)[:-1]],
    "ENE_po + d-1 ENE_in [24h chain]": ene_po + np.r_[0.0, ene_in[:-1]],
    "all_3_confirm (ENE_po>0 & SUP_ac<0 & INV_ac>0)": ((ene_po > 0) & (sup_ac < 0) & (inv_ac_p > 0)).astype(float),
    "all_3_bear (ENE_po<0 & SUP_ac>0 & INV_po>0)": ((ene_po < 0) & (sup_ac > 0) & (inv_po > 0)).astype(float),
    "open_count_ENE_SUP_INV": ene_po_p+ene_po_n+sup_ac_p+sup_ac_n+inv_po_p+inv_po_n,
    "ENE_po * r_prev_day": ene_po * np.r_[0.0, r_d[:-1]],
    "r08_open_ret * (ENE_po-SUP_ac)": ((h["close"].values[::12]/h["open"].values[::12]-1)*1e4) * (ene_po - sup_ac),
    "ENE_po_sign * (ENE_po^2)": ene_po * np.abs(ene_po),
}
for nm, x in tests.items():
    if np.std(x) < 1e-12:
        continue
    c_raw = np.corrcoef(x, r_d)[0, 1]
    c_res = np.corrcoef(x, resid)[0, 1]
    t_res = c_res * np.sqrt((DEV_DAYS - 2) / max(1 - c_res**2, 1e-9))
    if abs(t_res) >= 1.5 or abs(c_raw) >= 0.06:
        print(f"  {nm:46s} | raw={c_raw:+.3f}  res={c_res:+.3f} (t={t_res:+.2f})")

# 4. CHECK: DOES THE GENERATOR HAVE EXACT CONDITIONED BAR-LEVEL / SEQUENTIAL PATTERNS?
# Test: on bar t, after an intraday headline arrives in category C, what is the correlation with
# (a) past 1h return, (b) next 1h/3h/6h/12h return, (c) same-bar co-occurring headlines, (d) prior opening news!
print("\n=== 4. INTRADAY SEQUENCE: SAME-DAY OPENING vs INTRADAY HEADLINES -> REMAINING DAY RET ===")
# Compare opening core3 = ene_po - sup_ac + inv_ac vs intraday ene_in / sup_in / inv_in!
open_core = ene_po - sup_ac + inv_ac
in_tri = ene_in - sup_in + inv_in
print(f"  corr(open_core, in_tri) = {np.corrcoef(open_core, in_tri)[0,1]:+.3f}")
# Check bar-level intraday rare events interacting with open_core and r_08!
bar_ret = (h["close"].values / h["open"].values - 1.0) * 1e4
lret = np.r_[0.0, np.diff(np.log(h["close"].values))]
# Check exact lag-by-lag intraday reaction to ALL 3 intraday rare signals
for cat, sg, lbl in [("ENERGY_COSTS", -1, "int_ENE-"), ("SUPPLY_DISRUPTION", -1, "int_SUP-"), ("INVENTORIES", 1, "int_INV+")]:
    sub = n[(n["category"] == cat) & (n["window"] == "intraday") & (n["sgn"] == sg)]
    bi = sub["bar_idx"].values
    valid = bi + 12 < DEV_N
    bi = bi[valid]
    cpx = h["close"].values
    opx = h["open"].values
    r_prev = (opx[bi] / opx[np.maximum(bi - 3, 0)] - 1) * 1e4
    r_01 = (cpx[bi] / opx[bi] - 1) * 1e4
    r_13 = (cpx[bi + 2] / cpx[bi] - 1) * 1e4
    r_36 = (cpx[bi + 5] / cpx[bi + 2] - 1) * 1e4
    r_612 = (cpx[bi + 11] / cpx[bi + 5] - 1) * 1e4
    # Conditional on open_core alignment vs contradiction!
    oc = open_core[bi // 12]
    print(f"  {lbl} (n={len(bi)}): prev3={r_prev.mean():+5.1f} | [0,1]={r_01.mean():+5.1f} [1,3]={r_13.mean():+5.1f} [3,6]={r_36.mean():+5.1f} [6,12]={r_612.mean():+5.1f} | "
          f"oc>0: {((cpx[bi+11]/opx[bi]-1)*1e4)[oc>0].mean():+5.1f}({(oc>0).sum()}) vs oc<0: {((cpx[bi+11]/opx[bi]-1)*1e4)[oc<0].mean():+5.1f}({(oc<0).sum()})")

# 5. CHECK STRENGTH EFFECT ON CORE 3 (does strength help or hurt?)
print("\n=== 5. STRENGTH CHECK ON CORE 3 (unweighted vs strength-weighted vs high-strength only) ===")
for cat, win, sg in [("ENERGY_COSTS", "pre_open", 1), ("SUPPLY_DISRUPTION", "after_close", -1), ("INVENTORIES", "after_close", 1), ("INVENTORIES", "pre_open", -1)]:
    su = g(cat, win, col="sgn") * sg
    sw = g(cat, win, col="wsgn") * sg
    sub = n[(n["category"]==cat)&(n["window"]==win)]
    sh = (sub[sub["strength"]>=0.5].groupby("day_idx")["sgn"].sum().reindex(range(DEV_DAYS),fill_value=0).values) * sg
    sl = (sub[sub["strength"]<0.5].groupby("day_idx")["sgn"].sum().reindex(range(DEV_DAYS),fill_value=0).values) * sg
    print(f"  {cat[:4]}_{win[:2]}({sg:+d}) | unit={np.corrcoef(su,r_d)[0,1]:+.3f}  wt={np.corrcoef(sw,r_d)[0,1]:+.3f}  hi>=0.5={np.corrcoef(sh,r_d)[0,1]:+.3f}  lo<0.5={np.corrcoef(sl,r_d)[0,1]:+.3f}")

# 6. CHECK CONDITIONAL DAY RETURN BY EXACT PAIR: (ene_ac-, inv_ac+, sup_po-) & (inv_po, ene_po, sup_ac)
print("\n=== 6. CHECK RARE AFTER_CLOSE/PRE_OPEN COMBO: EXACT DAY MEANS & COUNTS ===")
for nm, m in [
    ("any_rare_bull (inv_ac+ & !ene_ac-)", (inv_ac_p > 0) & (ene_ac_n == 0)),
    ("ene_ac- & !inv_ac+", (ene_ac_n > 0) & (inv_ac_p == 0)),
    ("both inv_ac+ & ene_ac-", (inv_ac_p > 0) & (ene_ac_n > 0)),
    ("po_SUP- & !ene_ac-", (sup_po_n > 0) & (ene_ac_n == 0)),
    ("core3>=+3", (ene_po - sup_ac + inv_ac) >= 3),
    ("core3==+2", (ene_po - sup_ac + inv_ac) == 2),
    ("core3==+1", (ene_po - sup_ac + inv_ac) == 1),
    ("core3==0", (ene_po - sup_ac + inv_ac) == 0),
    ("core3==-1", (ene_po - sup_ac + inv_ac) == -1),
    ("core3==-2", (ene_po - sup_ac + inv_ac) == -2),
    ("core3<=-3", (ene_po - sup_ac + inv_ac) <= -3),
    ("ENE_po=0 & SUP_ac=0 & INV_ac=0", (ene_po == 0) & (sup_ac == 0) & (inv_ac == 0)),
]:
    if m.sum() >= 5:
        v = r_d[m]
        se = v.std(ddof=1)/np.sqrt(len(v)) if len(v)>1 else np.nan
        print(f"  {nm:36s}: n={m.sum():4d}  mean={v.mean():+6.1f}bp (t={v.mean()/se:+.2f})  hit>0={(v>0).mean()*100:4.1f}%")
