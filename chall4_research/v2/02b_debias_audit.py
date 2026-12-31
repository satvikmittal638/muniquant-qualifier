"""Chall4 v2 De-Biased & Incremental-Sharpe Audit (strictly DEV-only, first 16,752 bars).
Separates genuine new links (esp. F7 & F8, 2025–2026) from base-rate artifacts and overfitting.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

DATA = (Path(__file__).resolve().parents[2] / "practice_chall/muniquant_qualifier_history 4")
CUT = 16752
DAYS = CUT // 12
BLOCK = 2040
ANNUAL_H = np.sqrt(252 * 12)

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
def cw_hr(cat, hlo, hhi, lag=0):
    s = n[(n.window=="intraday")&(n.category==cat)&(n.hr_t>=hlo)&(n.hr_t<=hhi)].groupby("di")["sgn"].sum().reindex(range(DAYS), fill_value=0.0).to_numpy()
    return np.r_[np.zeros(lag), s[:-lag]] if lag > 0 else s
def cw_cnt(cat, win, sent=None, lag=0):
    m = (n.category==cat)&(n.window==win)
    if sent is not None:
        m &= (n.sgn == sent)
    s = n[m].groupby("di").size().reindex(range(DAYS), fill_value=0).to_numpy(float)
    return np.r_[np.zeros(lag), s[:-lag]] if lag > 0 else s

stock = 2 * dflag("INVENTORIES", "pre_open", "negative") - 1
rev = dflag("INVENTORIES", "after_close", "positive")
dem = np.sign(cw_sum("PHYSICAL_DEMAND", "pre_open") + cw_sum("PHYSICAL_DEMAND", "after_close"))
prev_inv_p = n[(n.window=="intraday")&(n.sentiment=="positive")&(n.category=="INVENTORIES")]
d_str = days_ts.dt.strftime("%Y-%m-%d")
warn = np.r_[0, d_str.isin(set(prev_inv_p["tradable_from_bar"].dt.strftime("%Y-%m-%d"))).to_numpy(int)[:-1]]
ic_d = np.where(warn == 1, np.minimum(np.clip(stock + rev - dem, -2, 2), 0), np.clip(stock + rev - dem, -2, 2)).astype(float)
resid_d = ret_d - (np.cov(ret_d, ic_d)[0, 1] / np.var(ic_d)) * ic_d

# 1. Exact 2x2 table of op(GEOP) x op(TRAD) — check if ALL 4 cells work!
print("=== 1. EXACT 2x2 OF op(GEOP) x op(TRAD) (BOTH 50/50 RARE CLASSES!) ===")
gp = cw_sum("GEOPOLITICS", "pre_open") + cw_sum("GEOPOLITICS", "after_close")
tr = cw_sum("TRADE_POLICY", "pre_open") + cw_sum("TRADE_POLICY", "after_close")
for s1 in [-1, 1]:
    for s2 in [-1, 1]:
        m = (np.sign(gp)==s1) & (np.sign(tr)==s2)
        mr = m & (fold_d>=7)
        print(f"  GEOP={s1:+d} TRAD={s2:+d}: ALL n={m.sum():2d} ret={ret_d[m].mean():+6.1f}bp res={resid_d[m].mean():+6.1f}bp | F78 n={mr.sum():2d} ret={ret_d[mr].mean():+6.1f}bp")
# Split by pre_open vs after_close!
gp_po, gp_ac = cw_sum("GEOPOLITICS", "pre_open"), cw_sum("GEOPOLITICS", "after_close")
tr_po, tr_ac = cw_sum("TRADE_POLICY", "pre_open"), cw_sum("TRADE_POLICY", "after_close")
for nm, a, b in [("GEOP_po*TRAD_ac", gp_po, tr_ac), ("GEOP_ac*TRAD_po", gp_ac, tr_po), ("GEOP_po*TRAD_po", gp_po, tr_po), ("GEOP_ac*TRAD_ac", gp_ac, tr_ac)]:
    x = np.sign(a) * np.sign(b)
    act = x != 0
    if act.sum() >= 5:
        v = x[act] * ret_d[act]
        v2 = (x[act & (fold_d>=7)] * ret_d[act & (fold_d>=7)])
        print(f"  {nm:18s}: n={act.sum():2d} signed_ret={v.mean():+6.1f}bp | F78 n={len(v2):2d} {v2.mean():+6.1f}bp")

# 2. De-biased check of the 8/8 pairs from Section 7!
print("\n=== 2. DE-BIASED CHECK (CENTER EACH LEG!) OF SECTION-7 PAIRS ===")
ene_po, ene_ac = cw_sum("ENERGY_COSTS", "pre_open"), cw_sum("ENERGY_COSTS", "after_close")
sup_po, sup_ac = cw_sum("SUPPLY_DISRUPTION", "pre_open"), cw_sum("SUPPLY_DISRUPTION", "after_close")
inv_po, inv_ac = cw_sum("INVENTORIES", "pre_open"), cw_sum("INVENTORIES", "after_close")
p_ene_in = np.r_[0.0, cw_sum("ENERGY_COSTS", "intraday")[:-1]]
p_sup_in = np.r_[0.0, cw_sum("SUPPLY_DISRUPTION", "intraday")[:-1]]
p_inv_in = np.r_[0.0, cw_sum("INVENTORIES", "intraday")[:-1]]
op_ene = ene_po + ene_ac
op_sup = sup_po + sup_ac
op_inv = inv_po + inv_ac
# Also check excluding Thu/Fri!
no_tf = (wd_d != 3) & (wd_d != 4)
def c(v): return v - v.mean()
for nm, x in [
    ("c(in-1(SUP))*c(op(SUP))", c(p_sup_in)*c(op_sup)),
    ("c(in-1(INV))*c(op(ENE))", c(p_inv_in)*c(op_ene)),
    ("c(op-1(SUP))*c(op(ENE))", c(np.r_[0,op_sup[:-1]])*c(op_ene)),
    ("c(in-1(ENE))*c(op(SUP))", c(p_ene_in)*c(op_sup)),
    ("c(in-1(INV))*c(ENE_po)", c(p_inv_in)*c(ene_po)),
    ("c(in-1(SUP))*c(SUP_ac)", c(p_sup_in)*c(sup_ac)),
    ("c(in-1(ENE))*c(SUP_ac)", c(p_ene_in)*c(sup_ac)),
    ("in-1(INV_in+) * ENE_po", cw_cnt("INVENTORIES","intraday",1,1)*ene_po),
    ("in-1(SUP_in-) * SUP_ac", cw_cnt("SUPPLY_DISRUPTION","intraday",-1,1)*sup_ac),
    ("in-1(ENE_in-) * ENE_po", cw_cnt("ENERGY_COSTS","intraday",-1,1)*ene_po),
    ("in-1(INV_in-) * ENE_po", cw_cnt("INVENTORIES","intraday",-1,1)*ene_po),
    ("c(in-1(INV)) [alone]", c(p_inv_in)),
    ("c(in-1(SUP)) [alone]", c(p_sup_in)),
    ("c(in-1(ENE)) [alone]", c(p_ene_in)),
    ("c(in-1(SUP))*c(SUP_ac) noTF", c(p_sup_in)*c(sup_ac)),
    ("c(in-1(INV))*c(ENE_po) noTF", c(p_inv_in)*c(ene_po)),
]:
    m = no_tf if nm.endswith("noTF") else np.ones(DAYS, bool)
    r1 = np.corrcoef(x[m], resid_d[m])[0, 1]
    r_f16 = np.corrcoef(x[m&(fold_d<=6)], resid_d[m&(fold_d<=6)])[0, 1]
    r_f78 = np.corrcoef(x[m&(fold_d>=7)], resid_d[m&(fold_d>=7)])[0, 1]
    t = r1 * np.sqrt((m.sum()-2)/max(1-r1**2,1e-9))
    print(f"  {nm:30s} | ALL={r1:+.3f}(t={t:+.2f})  F16={r_f16:+.3f}  F78={r_f78:+.3f}")

# 3. Check ALL pairwise CENTERED interactions across ALL 9 categories (noThuFri check too!)
print("\n=== 3. ALL 9x9 CENTERED (op_A x op_B) & (in-1_A x op_B) ON resid_d (|t|>=2.6) ===")
cats = sorted(n["category"].unique())
op_c = {cat: cw_sum(cat, "pre_open") + cw_sum(cat, "after_close") for cat in cats}
in1_c = {cat: np.r_[0.0, cw_sum(cat, "intraday")[:-1]] for cat in cats}
# Remove linear effects of ENE_po (on Fri) and SUP_ac (on Thu) too!
X_ctrl = np.column_stack([
    np.ones(DAYS), ic_d, ene_po, sup_ac, ene_po*(wd_d==4), sup_ac*(wd_d==3),
])
beta_c, *_ = np.linalg.lstsq(X_ctrl, ret_d, rcond=None)
res2_d = ret_d - X_ctrl @ beta_c
print(f"  Control R2 (ic_d + ENE_po + SUP_ac + Fri/Thu) = {1 - np.var(res2_d)/np.var(ret_d):.4f}")

hits = []
for i, ca in enumerate(cats):
    for j, cb in enumerate(cats):
        if i < j:
            x = c(op_c[ca]) * c(op_c[cb])
            r = np.corrcoef(x, res2_d)[0, 1]
            t = r * np.sqrt((DAYS-2)/max(1-r**2,1e-9))
            if abs(t) >= 2.3:
                c1 = np.corrcoef(x[fold_d<=6], res2_d[fold_d<=6])[0, 1]
                c2 = np.corrcoef(x[fold_d>=7], res2_d[fold_d>=7])[0, 1]
                hits.append((abs(t), f"op({ca[:4]})*op({cb[:4]})", r, t, c1, c2))
        x2 = c(in1_c[ca]) * c(op_c[cb])
        r2 = np.corrcoef(x2, res2_d)[0, 1]
        t2 = r2 * np.sqrt((DAYS-2)/max(1-r2**2,1e-9))
        if abs(t2) >= 2.5:
            c1 = np.corrcoef(x2[fold_d<=6], res2_d[fold_d<=6])[0, 1]
            c2 = np.corrcoef(x2[fold_d>=7], res2_d[fold_d>=7])[0, 1]
            hits.append((abs(t2), f"in1({ca[:4]})*op({cb[:4]})", r2, t2, c1, c2))
for _, nm, r, t, c1, c2 in sorted(hits, reverse=True)[:20]:
    print(f"  {nm:24s} | res2={r:+.3f}(t={t:+.2f})  F16={c1:+.3f}  F78={c2:+.3f}")

# 4. CHECK SINGLE-DAY INTRADAY **res2_d** FOR EVERY (CAT, WIN) AND **ALL 9 RARE CATEGORIES**!
print("\n=== 4. ALL 27 (CAT, WIN) ON **res2_d** (controls for ic_d + Thu SUP + Fri ENE!) ===")
for cat in cats:
    for win in ["after_close", "pre_open", "intraday"]:
        x = np.r_[0.0, cw_sum(cat, win)[:-1]] if win == "intraday" else cw_sum(cat, win)
        r = np.corrcoef(x, res2_d)[0, 1]
        t = r * np.sqrt((DAYS-2)/max(1-r**2,1e-9))
        c1 = np.corrcoef(x[fold_d<=6], res2_d[fold_d<=6])[0, 1]
        c2 = np.corrcoef(x[fold_d>=7], res2_d[fold_d>=7])[0, 1]
        if abs(t) >= 1.5 or abs(c2) >= 0.08:
            print(f"  {cat:17s} {win:11s} | res2={r:+.3f}(t={t:+.2f})  F16={c1:+.3f}  F78={c2:+.3f}")

# 5. CHECK **EXACT** HOUR-BY-HOUR `res2` OF `ANALYST_RESEARCH`, `TRADE_POLICY`, `GEOPOLITICS`, `PRODUCTION`, `MACRO`!
print("\n=== 5. RARE CATS EXACT INTRA-HOUR PROFILE (d-1 hour -> d ret, on res2_d, |t|>=2.0) ===")
for cat in ["ANALYST_RESEARCH", "TRADE_POLICY", "GEOPOLITICS", "PRODUCTION", "MACRO", "PHYSICAL_DEMAND", "ENERGY_COSTS", "SUPPLY_DISRUPTION", "INVENTORIES"]:
    for h_i in range(9, 20):
        x = cw_hr(cat, h_i, h_i, 1)
        if np.std(x) < 1e-9: continue
        r = np.corrcoef(x, res2_d)[0, 1]
        t = r * np.sqrt((DAYS-2)/max(1-r**2,1e-9))
        if abs(t) >= 2.2:
            c1 = np.corrcoef(x[fold_d<=6], res2_d[fold_d<=6])[0, 1]
            c2 = np.corrcoef(x[fold_d>=7], res2_d[fold_d>=7])[0, 1]
            print(f"  {cat:17s} hr={h_i:02d}(d-1) | res2={r:+.3f}(t={t:+.2f})  F16={c1:+.3f}  F78={c2:+.3f}  n={(x!=0).sum()}")

# 6. **WAIT A SECOND**: CHECK `in-1(CAT) * ret_d-1` OR **ALL 9** `open[cat]` x `rare_flag`!!
# AND CHECK `op(ANAL_po - ANAL_ac)`, `op(TRAD_ac)`, `op(GEOP_po)`, `in-1(TRAD_17_19)`, `in-1(ANAL_14_16)`, `in-1(SUP_neg_cnt)`
# INCREMENTAL FULL-PATH HOURLY SHARPE ON `inventory_chain` (BOTH lag=0 AND lag=1, 2.5bp/side, F1..F8!)
print("\n=== 6. CHECK **EXACT** `lag=0` & `lag=1` HOURLY SHARPE (2.5bp/side) OF `inventory_chain` + NEW CANDIDATES ===")
def eval_pos(q_d, fee=2.5, lag=0):
    q = np.repeat(np.asarray(q_d, dtype=int), 12)
    q_s = np.roll(q, lag)
    if lag > 0:
        q_s[:lag] = 0
    bar_r = cl / op - 1.0
    prev = np.r_[0, q_s[:-1]]
    turn = np.abs(q_s - prev)
    # 1 lot per unit notional? Wait: harness uses fixed lot = 25t @ price / 1e6!
    # Check exact simple return per unit (1 unit = 10% or 1 lot/cap2) — ratio is scale-invariant for Sharpe!
    hr = q_s * bar_r - turn * (fee * 1e-4)
    def sr_fn(arr):
        sd = np.std(arr, ddof=1)
        return float(np.mean(arr) / sd * ANNUAL_H) if sd > 0 else 0.0
    all_sr = sr_fn(hr)
    rec_sr = sr_fn(hr[fold_h >= 7])
    f7 = sr_fn(hr[fold_h == 7])
    f8 = sr_fn(hr[fold_h == 8])
    f16 = [sr_fn(hr[fold_h == f]) for f in range(1, 7)]
    return all_sr, rec_sr, f7, f8, min(f16 + [f7, f8])

anal_po = cw_sum("ANALYST_RESEARCH", "pre_open")
anal_ac = cw_sum("ANALYST_RESEARCH", "after_close")
trad_ac = cw_sum("TRADE_POLICY", "after_close")
geop_po = cw_sum("GEOPOLITICS", "pre_open")
gp_tr = np.sign(gp) * np.sign(tr)
anal_1416 = np.sign(cw_hr("ANALYST_RESEARCH", 14, 16, 1))
anal_1719 = np.sign(cw_hr("ANALYST_RESEARCH", 17, 19, 1))
trad_1719 = np.sign(cw_hr("TRADE_POLICY", 17, 19, 1))
sup_in_neg = (cw_cnt("SUPPLY_DISRUPTION", "intraday", -1, 1) > 0).astype(int)
ene_in_neg = (cw_cnt("ENERGY_COSTS", "intraday", -1, 1) > 0).astype(int)

# Also check **EXHAUSTION / INTRADAY REVERSAL** conditioned on inventory_chain!
# E.g. late day 17:00->19:00? No, keep daily baseline first, then test intraday!
ic_i = ic_d.astype(int)
variants = {
    "inventory_chain (BENCH)": ic_i,
    "ic + clip(TRAD_ac) [c2]": np.clip(ic_i + np.sign(trad_ac), -2, 2),
    "ic + clip(ANAL_po-ANAL_ac)": np.clip(ic_i + np.sign(anal_po - anal_ac), -2, 2),
    "ic + clip(-GEOP_po)": np.clip(ic_i - np.sign(geop_po), -2, 2),
    "ic + gp*tr [agree mod]": np.clip(ic_i + gp_tr, -2, 2),
    "ic + anal_1416 [d-1]": np.clip(ic_i + anal_1416, -2, 2),
    "ic - trad_1719 [d-1]": np.clip(ic_i - trad_1719, -2, 2),
    "ic - anal_1719 [d-1]": np.clip(ic_i - anal_1719, -2, 2),
    "ic + rare_story_v1 (c2)": np.clip(ic_i + np.sign(anal_po - anal_ac) + gp_tr - np.sign(geop_po), -2, 2),
    "ic + rare_story_v2 (c3)": np.clip(ic_i + gp_tr + anal_1416 - trad_1719, -3, 3),
    "ic + inv_sup_neg (c2)": np.clip(ic_i + sup_in_neg, -2, 2),
    "ic + inv_ene_sup_neg (c2)": np.clip(ic_i + ((sup_in_neg+ene_in_neg)>0).astype(int), -2, 2),
    "ic + inv_ene_sup_neg (veto+1)": np.where(warn==1, np.minimum(np.clip(stock+rev-dem+sup_in_neg,-2,2),0), np.clip(stock+rev-dem+sup_in_neg,-2,2)),
    "ic + cap3 (no new sig)": np.where(warn==1, np.minimum(stock+rev-dem,0), stock+rev-dem),
}
for lbl, qd in variants.items():
    a0, r0, f70, f80, m0 = eval_pos(qd, 2.5, 0)
    a1, r1, f71, f81, m1 = eval_pos(qd, 2.5, 1)
    print(f"  {lbl:30s} | L0: ALL={a0:.2f} R78={r0:.2f}(F7={f70:.2f},F8={f80:.2f}) min={m0:.2f} | L1: ALL={a1:.2f} R78={r1:.2f}(F7={f71:.2f},F8={f81:.2f}) min={m1:.2f}")

# 7. Check `prev_ANAL_in_14_16` + `prev_TRAD_in_17_19` + `prev_ANAL_in_17_19` **BY YEAR 2021..2026** (sanity vs overfitting!)
print("\n=== 7. SANITY CHECK: EXACT YEARLY n & bp FOR TOP RARE-STORY LEADS ===")
yrs = days_ts.dt.year.values
for nm, x in [
    ("op(GEOP)*op(TRAD)", gp_tr),
    ("ANAL_14_16 (d-1)", anal_1416),
    ("-TRAD_17_19 (d-1)", -trad_1719),
    ("-ANAL_17_19 (d-1)", -anal_1719),
    ("ANAL_po - ANAL_ac", np.sign(anal_po - anal_ac)),
    ("TRAD_ac - ANAL_ac", np.sign(trad_ac - anal_ac)),
    ("-GEOP_po", -np.sign(geop_po)),
    ("SUP_in- (d-1)", sup_in_neg),
    ("SUP_in- >=2 (d-1)", (cw_cnt("SUPPLY_DISRUPTION","intraday",-1,1)>=2).astype(int)),
    ("ENE_in- (d-1)", ene_in_neg),
]:
    parts = []
    for yr in range(2021, 2027):
        m = (yrs==yr) & (x!=0)
        if m.sum():
            parts.append(f"{yr%100}:{(x[m]*ret_d[m]).mean():+4.0f}({m.sum()})")
    act = x != 0
    print(f"  {nm:20s} n={act.sum():3d} | " + " ".join(parts))

# 8. **CHECK EXACT `TRAD_ac` / `ANAL_po` / `GEOP_po` / `PROD` / `MACR` AT **TRADABLE_FROM_BAR** (INTRADAY!)**
# And check `c(in1(SUP)) * c(op(ENE))` and `c(in1(INV)) * c(op(ENE))` and **WAIT — WHAT ABOUT `r08` / `14:00`?**
print("\n=== 8. INTRADAY EXHAUSTION/CONDITIONING CHECK: `inventory_chain` + `08:00`..`17:00` PRICE ===")
r_mat = br.reshape(DAYS, 12)
def eval_intraday_overlay(base_qd, mod_fn, fee=2.5, lag=0):
    q = np.repeat(np.asarray(base_qd, dtype=int), 12).copy()
    mod_fn(q)
    q_s = np.roll(q, lag)
    if lag > 0: q_s[:lag] = 0
    bar_r = cl / op - 1.0
    prev = np.r_[0, q_s[:-1]]
    hr = q_s * bar_r - np.abs(q_s - prev) * (fee * 1e-4)
    def sf(a): sd = np.std(a, ddof=1); return float(np.mean(a)/sd*ANNUAL_H) if sd > 0 else 0.0
    return sf(hr), sf(hr[fold_h>=7]), sf(hr[fold_h==7]), sf(hr[fold_h==8]), min(sf(hr[fold_h==f]) for f in range(1,9))

# Test a) exit early if morning move reversed against ic_d? b) boost/exit at 14:00? c) intraday rare events!
for lbl, fn in [
    ("exit 18-19 if r08..17 * ic < 0", lambda q: [q.__setitem__(slice(d*12+10, d*12+12), 0) for d in range(DAYS) if ic_i[d]*r_mat[d,:10].sum() < 0]),
    ("reduce to 0 at 15-19 if r08..14*ic<0", lambda q: [q.__setitem__(slice(d*12+7, d*12+12), 0) for d in range(DAYS) if ic_i[d]*r_mat[d,:7].sum() < 0]),
    ("flat at 09..19 if |r08|>80bp & against ic", lambda q: [q.__setitem__(slice(d*12+1, d*12+12), 0) for d in range(DAYS) if ic_i[d]*r_mat[d,0] < -80]),
    ("boost +1 at 09..19 if r08 agrees & >20bp", lambda q: [q.__setitem__(slice(d*12+1, d*12+12), np.clip(ic_i[d]+np.sign(ic_i[d]),-2,2)) for d in range(DAYS) if ic_i[d]!=0 and ic_i[d]*r_mat[d,0] > 20]),
    ("intra: exit long if INV+ arrives today!", lambda q: None),
]:
    if "INV+" in lbl:
        q = np.repeat(ic_i, 12).copy()
        invp_h = np.zeros(CUT, int)
        ss = n[(n.window=="intraday")&(n.category=="INVENTORIES")&(n.sgn==1)]
        invp_h[ss["bi"].values] = 1
        for d in range(DAYS):
            hit = np.flatnonzero(invp_h[d*12:(d+1)*12])
            if len(hit) and ic_i[d] > 0:
                q[d*12 + hit[0] : (d+1)*12] = 0
        # eval directly
        def _e(qq, lag):
            qs = np.roll(qq, lag); qs[:lag] = 0
            hr = qs*(cl/op-1) - np.abs(qs-np.r_[0,qs[:-1]])*2.5e-4
            sf = lambda a: float(np.mean(a)/np.std(a,ddof=1)*ANNUAL_H)
            return sf(hr), sf(hr[fold_h>=7]), sf(hr[fold_h==7]), sf(hr[fold_h==8]), min(sf(hr[fold_h==f]) for f in range(1,9))
        print(f"  {lbl:42s} | L0: ALL={_e(q,0)[0]:.2f} R78={_e(q,0)[1]:.2f}(F7={_e(q,0)[2]:.2f},F8={_e(q,0)[3]:.2f}) | L1: ALL={_e(q,1)[0]:.2f} R78={_e(q,1)[1]:.2f}(F7={_e(q,1)[2]:.2f},F8={_e(q,1)[3]:.2f})")
    else:
        a0,r0,f70,f80,m0 = eval_intraday_overlay(ic_i, fn, 2.5, 0)
        a1,r1,f71,f81,m1 = eval_intraday_overlay(ic_i, fn, 2.5, 1)
        print(f"  {lbl:42s} | L0: ALL={a0:.2f} R78={r0:.2f}(F7={f70:.2f},F8={f80:.2f}) | L1: ALL={a1:.2f} R78={r1:.2f}(F7={f71:.2f},F8={f81:.2f})")

# Test SAME-DAY intraday ENE- / SUP- / INV+ (exit short on ENE-/SUP-, exit long on INV+)!
q_intra_both = np.repeat(ic_i, 12).copy()
ev_invp = set(n[(n.window=="intraday")&(n.category=="INVENTORIES")&(n.sgn==1)]["bi"].values)
ev_enen = set(n[(n.window=="intraday")&(n.category=="ENERGY_COSTS")&(n.sgn==-1)]["bi"].values)
ev_supn = set(n[(n.window=="intraday")&(n.category=="SUPPLY_DISRUPTION")&(n.sgn==-1)]["bi"].values)
for d in range(DAYS):
    cur = ic_i[d]
    for hi in range(12):
        bi = d*12 + hi
        if bi in ev_invp and cur > 0: cur = 0
        if (bi in ev_enen or bi in ev_supn) and cur < 0: cur = 0
        q_intra_both[bi] = cur
def _e2(qq, lag):
    qs = np.roll(qq, lag); qs[:lag] = 0
    hr = qs*(cl/op-1) - np.abs(qs-np.r_[0,qs[:-1]])*2.5e-4
    sf = lambda a: float(np.mean(a)/np.std(a,ddof=1)*ANNUAL_H)
    return sf(hr), sf(hr[fold_h>=7]), sf(hr[fold_h==7]), sf(hr[fold_h==8]), min(sf(hr[fold_h==f]) for f in range(1,9))
print(f"  {'same-day INV+ vetoL & ENE-/SUP- vetoS':42s} | L0: ALL={_e2(q_intra_both,0)[0]:.2f} R78={_e2(q_intra_both,0)[1]:.2f}(F7={_e2(q_intra_both,0)[2]:.2f},F8={_e2(q_intra_both,0)[3]:.2f}) | L1: ALL={_e2(q_intra_both,1)[0]:.2f} R78={_e2(q_intra_both,1)[1]:.2f}(F7={_e2(q_intra_both,1)[2]:.2f},F8={_e2(q_intra_both,1)[3]:.2f})")
PY