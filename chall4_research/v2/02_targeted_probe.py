"""Chall4 v2 Targeted Probe: test every genuinely new lead across F1..F8 individually,
residualized against inventory_chain, strictly DEV-only (first 16,752 bars).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

DATA = (Path(__file__).resolve().parents[2] / "practice_chall/muniquant_qualifier_history 4")
CUT = 16752
DAYS = CUT // 12
BLOCK = 2040

h = pd.read_csv(DATA / "prices_hourly.csv", nrows=CUT, parse_dates=["timestamp", "bar_end"])
n_raw = pd.read_csv(DATA / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
n = n_raw[(n_raw["tradable_from_bar"] <= h["timestamp"].iloc[-1]) & (n_raw["timestamp"] <= h["bar_end"].iloc[-1])].copy()
del n_raw

bmap = {ts: i for i, ts in enumerate(h["timestamp"])}
n["bi"] = n["tradable_from_bar"].map(bmap).astype(int)
n["di"] = n["bi"] // 12
n["hr_t"] = n["tradable_from_bar"].dt.hour
n["sgn"] = np.where(n["sentiment"] == "positive", 1.0, -1.0)
op = h["open"].astype(float).values
cl = h["close"].astype(float).values
vol = h["volume_lots"].astype(float).values
br = (cl / op - 1.0) * 1e4
ret_d = (cl[11::12] / op[::12] - 1.0) * 1e4
days_ts = h["timestamp"].iloc[::12].reset_index(drop=True)
wd_d = days_ts.dt.dayofweek.values

fold_d = np.zeros(DAYS, dtype=int)
fold_h = np.zeros(CUT, dtype=int)
for f in range(8):
    s = CUT - (8 - f) * BLOCK
    fold_h[s:s + BLOCK] = f + 1
    fold_d[s // 12:(s + BLOCK) // 12] = f + 1

o = n[n.hr_t == 8]
def dflag(cat, win, sent):
    return days_ts.isin(o[(o.category==cat)&(o.window==win)&(o.sentiment==sent)]["tradable_from_bar"]).to_numpy(int)
def cw_sum(cat, win):
    return n[(n.category==cat)&(n.window==win)].groupby("di")["sgn"].sum().reindex(range(DAYS), fill_value=0.0).to_numpy()
def cw_hr_sum(cat, hlo, hhi, lag_days=0):
    s = n[(n.window=="intraday")&(n.category==cat)&(n.hr_t>=hlo)&(n.hr_t<=hhi)].groupby("di")["sgn"].sum().reindex(range(DAYS), fill_value=0.0).to_numpy()
    return np.r_[np.zeros(lag_days), s[:-lag_days]] if lag_days > 0 else s

# Exact inventory_chain
stock = 2 * dflag("INVENTORIES", "pre_open", "negative") - 1
rev = dflag("INVENTORIES", "after_close", "positive")
dem = np.sign(cw_sum("PHYSICAL_DEMAND", "pre_open") + cw_sum("PHYSICAL_DEMAND", "after_close"))
prev_inv_p = n[(n.window=="intraday")&(n.sentiment=="positive")&(n.category=="INVENTORIES")]
d_str = days_ts.dt.strftime("%Y-%m-%d")
warn = np.r_[0, d_str.isin(set(prev_inv_p["tradable_from_bar"].dt.strftime("%Y-%m-%d"))).to_numpy(int)[:-1]]
ic_d = np.where(warn == 1, np.minimum(np.clip(stock + rev - dem, -2, 2), 0), np.clip(stock + rev - dem, -2, 2)).astype(float)
resid_d = ret_d - (np.cov(ret_d, ic_d)[0, 1] / np.var(ic_d)) * ic_d

def show_folds(name, x, y=resid_d):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 40 or np.std(x[ok]) < 1e-12:
        return
    ca = np.corrcoef(x[ok], y[ok])[0, 1]
    t = ca * np.sqrt((ok.sum()-2)/max(1-ca**2, 1e-9))
    sgn = 1 if ca >= 0 else -1
    fs = []
    pos78 = 0
    same = 0
    for f in range(1, 9):
        m = ok & (fold_d == f)
        cf = np.corrcoef(x[m], y[m])[0, 1] if (m.sum()>10 and np.std(x[m])>1e-12) else np.nan
        if np.isfinite(cf) and cf * sgn > 0:
            same += 1
            if f >= 7: pos78 += 1
        fs.append(f"{cf:+.2f}")
    # Also raw (non-residual) active mean signed bp
    act = (x != 0) & np.isfinite(x)
    m_bp = (np.sign(x[act]) * sgn * ret_d[act]).mean() if act.sum() else np.nan
    r_bp = (np.sign(x[act & (fold_d>=7)]) * sgn * ret_d[act & (fold_d>=7)]).mean() if (act & (fold_d>=7)).sum() else np.nan
    print(f"  {name:30s} | res={ca:+.3f}(t={t:+.2f}) {same}/8 (78:{pos78}/2) bp={m_bp:+5.1f}(r78={r_bp:+5.1f},n={act.sum():4d}) | {' '.join(fs)}")

print("=== A. RARE CLASSES, WINDOW CONTRASTS, & REAL-WORLD PAIRS (ON RESIDUALIZED ret_d!) ===")
# Check EVERY rare class: ac vs po vs prev-day intra!
anal_po = cw_sum("ANALYST_RESEARCH", "pre_open")
anal_ac = cw_sum("ANALYST_RESEARCH", "after_close")
trad_po = cw_sum("TRADE_POLICY", "pre_open")
trad_ac = cw_sum("TRADE_POLICY", "after_close")
geop_po = cw_sum("GEOPOLITICS", "pre_open")
geop_ac = cw_sum("GEOPOLITICS", "after_close")
prod_po = cw_sum("PRODUCTION", "pre_open")
prod_ac = cw_sum("PRODUCTION", "after_close")
macr_po = cw_sum("MACRO", "pre_open")
macr_ac = cw_sum("MACRO", "after_close")
phys_po = cw_sum("PHYSICAL_DEMAND", "pre_open")
phys_ac = cw_sum("PHYSICAL_DEMAND", "after_close")

ene_po = cw_sum("ENERGY_COSTS", "pre_open")
ene_ac = cw_sum("ENERGY_COSTS", "after_close")
sup_po = cw_sum("SUPPLY_DISRUPTION", "pre_open")
sup_ac = cw_sum("SUPPLY_DISRUPTION", "after_close")
inv_po = cw_sum("INVENTORIES", "pre_open")
inv_ac = cw_sum("INVENTORIES", "after_close")

# Prior-day intraday
prev_ene_in = np.r_[0.0, cw_sum("ENERGY_COSTS", "intraday")[:-1]]
prev_sup_in = np.r_[0.0, cw_sum("SUPPLY_DISRUPTION", "intraday")[:-1]]
prev_inv_in = np.r_[0.0, cw_sum("INVENTORIES", "intraday")[:-1]]
prev_trad_in = np.r_[0.0, cw_sum("TRADE_POLICY", "intraday")[:-1]]
prev_phys_in = np.r_[0.0, cw_sum("PHYSICAL_DEMAND", "intraday")[:-1]]
prev_anal_in = np.r_[0.0, cw_sum("ANALYST_RESEARCH", "intraday")[:-1]]
prev_geop_in = np.r_[0.0, cw_sum("GEOPOLITICS", "intraday")[:-1]]
prev_macr_in = np.r_[0.0, cw_sum("MACRO", "intraday")[:-1]]
prev_prod_in = np.r_[0.0, cw_sum("PRODUCTION", "intraday")[:-1]]

cands = [
    ("ANAL_po - ANAL_ac", anal_po - anal_ac),
    ("TRAD_ac - TRAD_po", trad_ac - trad_po),
    ("TRAD_ac", trad_ac),
    ("ANAL_po", anal_po),
    ("ANAL_ac", anal_ac),
    ("GEOP_po", geop_po),
    ("GEOP_ac", geop_ac),
    ("PROD_po - PROD_ac", prod_po - prod_ac),
    ("MACR_po + MACR_ac", macr_po + macr_ac),
    ("TRAD_ac - ANAL_ac", trad_ac - anal_ac),
    ("ANAL_po - GEOP_po", anal_po - geop_po),
    ("op(GEOP)*op(TRAD)", (geop_po+geop_ac)*(trad_po+trad_ac)),
    ("op(GEOP)*op(TRAD) sgn", np.sign(geop_po+geop_ac)*np.sign(trad_po+trad_ac)),
    ("prev_TRAD_in (d-1)", prev_trad_in),
    ("prev_TRAD_in_17_19 (d-1)", cw_hr_sum("TRADE_POLICY", 17, 19, 1)),
    ("prev_ANAL_in_17_19 (d-1)", cw_hr_sum("ANALYST_RESEARCH", 17, 19, 1)),
    ("prev_ANAL_in_14_16 (d-1)", cw_hr_sum("ANALYST_RESEARCH", 14, 16, 1)),
    ("prev_INV_in (d-1)", prev_inv_in),
    ("prev_ENE_in (d-1)", prev_ene_in),
    ("prev_SUP_in (d-1)", prev_sup_in),
    ("prev_ENE_in_15_19 (d-1)", cw_hr_sum("ENERGY_COSTS", 15, 19, 1)),
    ("prev_SUP_in + prev_ENE_in", prev_sup_in + prev_ene_in),
    ("prev_PHYS_in (d-1)", prev_phys_in),
    ("prev_PHYS_in * (wd==Fri)", prev_phys_in * (wd_d == 4)),
    ("TRAD_po * (wd==Wed)", trad_po * (wd_d == 2)),
    ("in-1(SUP)*op(SUP)", prev_sup_in * (sup_po + sup_ac)),
    ("in-1(INV)*op(ENE)", prev_inv_in * (ene_po + ene_ac)),
    ("op-1(SUP)*op(ENE)", np.r_[0.0, (sup_po+sup_ac)[:-1]] * (ene_po+ene_ac)),
    ("in-1(ENE)*op(SUP)", prev_ene_in * (sup_po + sup_ac)),
    ("ENE_po non-Fri", ene_po * (wd_d != 4)),
    ("SUP_ac non-Thu", sup_ac * (wd_d != 3)),
    ("ENE_po - SUP_ac non-ThuFri", (ene_po * (wd_d != 4)) - (sup_ac * (wd_d != 3))),
    ("SUP_po (non-Thu)", sup_po * (wd_d != 3)),
    ("SUP_po (all days)", sup_po),
    ("ENE_ac (all days)", ene_ac),
    ("rare_combo: TRAD_ac-ANAL_ac", trad_ac - anal_ac),
    ("all_rare_dir (T_ac-A_ac+A_po-G_po)", trad_ac - anal_ac + anal_po - geop_po),
    ("PHYS_po + PHYS_ac (check)", phys_po + phys_ac),
    ("RARE: inv_ac - ene_ac", inv_ac - ene_ac),
]
for nm, x in cands:
    show_folds(nm, x)

print("\n=== B. CHECK EXACT PAIRWISE CONDITION: in-1(INV) x op(ENE) & op(GEOP) x op(TRAD) ===")
for nm, a, b in [
    ("in-1(INV) x op(ENE)", prev_inv_in, ene_po + ene_ac),
    ("in-1(INV+) x ENE_po", (np.r_[0, cw_sum("INVENTORIES","intraday")[:-1]]), ene_po),
    ("warn x ENE_po", warn, ene_po),
    ("warn x SUP_ac", warn, sup_ac),
    ("op(GEOP) x op(TRAD)", geop_po+geop_ac, trad_po+trad_ac),
    ("prev_INV_in_neg x warn", (warn==0), prev_inv_in),
]:
    if nm == "op(GEOP) x op(TRAD)":
        for s1 in [-1, 1]:
            for s2 in [-1, 1]:
                m = (np.sign(a)==s1) & (np.sign(b)==s2)
                mr = m & (fold_d>=7)
                if m.sum() >= 5:
                    print(f"  GEOP={s1:+d} & TRAD={s2:+d}: ALL n={m.sum():3d} ret={ret_d[m].mean():+6.1f} res={resid_d[m].mean():+6.1f} | F78 n={mr.sum():2d} ret={ret_d[mr].mean():+6.1f}")
    elif nm == "warn x ENE_po":
        for wv in [0, 1]:
            for es in [-1, 0, 1]:
                m = (warn==wv) & (np.sign(b)==es)
                mr = m & (fold_d>=7)
                print(f"  warn={wv} & ENE_po={es:+d}: ALL n={m.sum():3d} ret={ret_d[m].mean():+6.1f} res={resid_d[m].mean():+6.1f} | F78 n={mr.sum():2d} ret={ret_d[mr].mean():+6.1f}")

print("\n=== C. CHECK EXACT DECOMPOSITION OF INVE_pre- + ENER_pre + SUPP_aft BY DAY-OF-WEEK (NON-Thu/Fri!) ===")
for nm, x in [("ENE_po", ene_po), ("SUP_ac", sup_ac), ("ENE_ac", ene_ac), ("SUP_po", sup_po), ("INV_ac", inv_ac), ("INV_po", inv_po)]:
    m = (wd_d != 3) & (wd_d != 4)
    c1 = np.corrcoef(x[m & (fold_d<=6)], resid_d[m & (fold_d<=6)])[0,1]
    c2 = np.corrcoef(x[m & (fold_d>=7)], resid_d[m & (fold_d>=7)])[0,1]
    ca = np.corrcoef(x[m], resid_d[m])[0,1]
    print(f"  {nm:8s} (Mon/Tue/Wed only) | res ALL={ca:+.3f}  F16={c1:+.3f}  F78={c2:+.3f}")

print("\n=== D. CHECK ALL 135 (DAY, CAT, WIN) FOR **F7 vs F8** AGREEMENT (NON-Thu SUP_af, NON-Fri ENE_pr) ===")
# Check Fri PHYS_in(d-1) specifically: pos vs neg counts & F1..F8!
print("  Fri prev_PHYS_in fold-by-fold (mean signed bp, -prev_PHYS_in):")
for f in range(1, 9):
    m = (wd_d == 4) & (fold_d == f) & (prev_phys_in != 0)
    if m.sum():
        v = -np.sign(prev_phys_in[m]) * ret_d[m]
        print(f"    F{f}: n={m.sum():2d}, mean={v.mean():+6.1f}bp")
print("  Wed TRAD_po fold-by-fold (mean signed bp, +TRAD_po):")
for f in range(1, 9):
    m = (wd_d == 2) & (fold_d == f) & (trad_po != 0)
    if m.sum():
        v = np.sign(trad_po[m]) * ret_d[m]
        print(f"    F{f}: n={m.sum():2d}, mean={v.mean():+6.1f}bp")

print("\n=== E. CHECK **EXACT** 17:00->18..19 & 08:00->09..19 & 11:00->12..19 CONTINUATION F1..F8!! ===")
r_mat = br.reshape(DAYS, 12)
for h_end in [8, 10, 11, 14, 15, 16, 17, 18]:
    idx = h_end - 8
    past = r_mat[:, :idx+1].sum(axis=1)
    fut = r_mat[:, idx+1:].sum(axis=1)
    fs = []
    for f in range(1, 9):
        m = fold_d == f
        fs.append(f"{np.corrcoef(past[m], fut[m])[0,1]:+.2f}")
    print(f"  08..{h_end:02d} -> {h_end+1:02d}..19 | {' '.join(fs)}")

print("\n=== F. CHECK MULTI-DAY **PRICE** & **VOL** & **IC_D** CONDITIONING (WHOLE 8 FOLDS) ===")
# What predicts WHEN inventory_chain works or fails?
ic_pnl = ic_d * ret_d
ic_act = ic_d != 0
rv10 = pd.Series(ret_d).rolling(10).std().shift(1).values
rv60 = pd.Series(ret_d).rolling(60).std().shift(1).values
vr_prev = rv10 / np.where(rv60>1e-6, rv60, np.nan)
r_prev1 = np.r_[np.nan, ret_d[:-1]]
r_prev5 = pd.Series(ret_d).rolling(5).sum().shift(1).values
for nm, z in [
    ("rv10", rv10), ("vr10/60", vr_prev),
    ("abs(r_prev1)", np.abs(r_prev1)),
    ("r_prev1 * ic_d", r_prev1 * ic_d),
    ("r_prev5 * ic_d", r_prev5 * ic_d),
    ("vol_prev_d", np.r_[np.nan, vol.reshape(DAYS,12).sum(1)[:-1]]),
    ("prev_ic * ic_d", np.r_[0.0, ic_d[:-1]] * ic_d),
    ("prev_pnl (ic_d-1*r-1)", np.r_[0.0, ic_pnl[:-1]]),
    ("ENE_po * ic_d", ene_po * ic_d),
    ("(-SUP_ac) * ic_d", (-sup_ac) * ic_d),
    ("TRAD_ac * ic_d", trad_ac * ic_d),
    ("(-ANAL_ac) * ic_d", (-anal_ac) * ic_d),
    ("ANAL_po * ic_d", anal_po * ic_d),
    ("(-GEOP_po) * ic_d", (-geop_po) * ic_d),
]:
    ok = ic_act & np.isfinite(z)
    c_all = np.corrcoef(z[ok], ic_pnl[ok])[0, 1]
    c_16 = np.corrcoef(z[ok & (fold_d<=6)], ic_pnl[ok & (fold_d<=6)])[0, 1]
    c_78 = np.corrcoef(z[ok & (fold_d>=7)], ic_pnl[ok & (fold_d>=7)])[0, 1]
    if abs(c_all) >= 0.04 or abs(c_78) >= 0.08:
        print(f"  {nm:24s} -> ic_pnl | ALL={c_all:+.3f}  F16={c_16:+.3f}  F78={c_78:+.3f}")

# Check **CONSECUTIVE** inventory/news headlines & **ABSENCE** of other news!
print("\n=== G. CHECK EXACT **NON-LINEAR / THRESHOLD** ON INVENTORY, ENE, SUP, RARE NEWS ===")
# Check count of total intraday ENE_neg / SUP_neg / INV_pos on d-1!
n_d_in_ene_n = n[(n.window=="intraday")&(n.category=="ENERGY_COSTS")&(n.sgn==-1)].groupby("di").size().reindex(range(DAYS), fill_value=0).to_numpy()
n_d_in_sup_n = n[(n.window=="intraday")&(n.category=="SUPPLY_DISRUPTION")&(n.sgn==-1)].groupby("di").size().reindex(range(DAYS), fill_value=0).to_numpy()
n_d_in_inv_p = n[(n.window=="intraday")&(n.category=="INVENTORIES")&(n.sgn==+1)].groupby("di").size().reindex(range(DAYS), fill_value=0).to_numpy()
for nm, arr in [("prev_cnt_in_ENE-", np.r_[0, n_d_in_ene_n[:-1]]), ("prev_cnt_in_SUP-", np.r_[0, n_d_in_sup_n[:-1]]), ("prev_cnt_in_INV+", np.r_[0, n_d_in_inv_p[:-1]])]:
    show_folds(nm, arr)
    # Check count>=2 vs ==1 vs ==0
    for cval in [0, 1, 2]:
        m = (arr == cval) if cval < 2 else (arr >= 2)
        if m.sum() >= 10:
            mr = m & (fold_d >= 7)
            print(f"    {nm} {'=='+str(cval) if cval<2 else '>=2'}: n={m.sum():4d} ret={ret_d[m].mean():+6.1f} res={resid_d[m].mean():+6.1f} | F78 n={mr.sum():3d} ret={ret_d[mr].mean():+6.1f}")
# Check if prev_day had **2+** consecutive days of INV+ or ENE- or stock==-1!
inv_neg_streak = np.zeros(DAYS)
cur = 0
for i in range(DAYS):
    cur = cur + 1 if stock[i] == -1 else 0
    inv_neg_streak[i] = cur
show_folds("streak_no_INVE_pre-", inv_neg_streak)
# Check **previous day** INVE_pre- -> today return (persistence of inventory shock across days!)
show_folds("lag1_INVE_pre- (d-1)", np.r_[0, stock[:-1]])
show_folds("lag1_INVE_aft+ (d-1)", np.r_[0, rev[:-1]])
show_folds("lag1_PHYS_both (d-1)", np.r_[0, dem[:-1]])
show_folds("lag2_INVE_pre- (d-2)", np.r_[0, 0, stock[:-2]])

# Check **exact hourly** residual return predictability! (are there hidden hourly autocorrelation / hour-specific news?)
print("\n=== H. CHECK HIDDEN **HOURLY** CORR: PREVIOUS HOUR RETURNS -> NEXT HOUR, **BY HOUR 08..19**, F16 vs F78 ===")
# Check r_mat[h] vs r_mat[h-1] and r_mat[h] vs r_mat[h-2] and r_mat[h] vs r_mat[h-3]!
print("  Target hr | lag1(F16/F78)  lag2(F16/F78)  lag3(F16/F78)  | mean_bp(F16/F78)")
for hi in range(1, 12):
    m1, m2 = fold_d <= 6, fold_d >= 7
    parts = []
    for lg in [1, 2, 3]:
        if hi - lg >= 0:
            c1 = np.corrcoef(r_mat[m1, hi-lg], r_mat[m1, hi])[0, 1]
            c2 = np.corrcoef(r_mat[m2, hi-lg], r_mat[m2, hi])[0, 1]
            parts.append(f"{c1:+.2f}/{c2:+.2f}")
        else:
            parts.append("  n/a    ")
    print(f"    {hi+8:02d}:00   |  {'    '.join(parts)}   | {r_mat[m1,hi].mean():+5.1f}/{r_mat[m2,hi].mean():+5.1f}")
# Check if r_mat[:, 11] (19:00 close) predicts next day 08:00 or 08..19!
c1_19 = np.corrcoef(r_mat[:-1, 11][fold_d[1:]<=6], ret_d[1:][fold_d[1:]<=6])[0,1]
c2_19 = np.corrcoef(r_mat[:-1, 11][fold_d[1:]>=7], ret_d[1:][fold_d[1:]>=7])[0,1]
print(f"  prev 19:00 -> next day 08..19: F16={c1_19:+.3f}, F78={c2_19:+.3f}")
c1_08 = np.corrcoef(r_mat[:-1, 11][fold_d[1:]<=6], r_mat[1:, 0][fold_d[1:]<=6])[0,1]
c2_08 = np.corrcoef(r_mat[:-1, 11][fold_d[1:]>=7], r_mat[1:, 0][fold_d[1:]>=7])[0,1]
print(f"  prev 19:00 -> next 08:00     : F16={c1_08:+.3f}, F78={c2_08:+.3f}")
# Check **bar-to-bar** 19:00 -> 08:00 vs **weekday** mean return!
print("\n=== I. CHECK WEEKDAY MEAN RETURN (F16 vs F78) & MONTH-OF-YEAR ===")
for di_w, dnm in enumerate(["Mon","Tue","Wed","Thu","Fri"]):
    m1 = (wd_d==di_w)&(fold_d<=6); m2 = (wd_d==di_w)&(fold_d>=7)
    print(f"  {dnm}: raw F16={ret_d[m1].mean():+5.1f} F78={ret_d[m2].mean():+5.1f} | res F16={resid_d[m1].mean():+5.1f} F78={resid_d[m2].mean():+5.1f}")
PY