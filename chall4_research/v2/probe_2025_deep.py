"""Chall4 v2 Deep 2025+ Cross-Tape Probe (Practice & C4 DEV ONLY <= 2026-04-24).
Tests distribution shifts at 2025-01-01, residualized 2-way Boolean logic,
core presence count vs paired (INVE_pre+ & INVE_pre-), news-hour/rare-cat replication,
and exact old-vs-new Sharpe comparisons (L0 & L1, 2.5bp/side).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = (Path(__file__).resolve().parents[2] / "practice_chall")
CUT = 16752
DAYS = CUT // 12
ANN = np.sqrt(252 * 12)


def load(subdir: str):
    p = ROOT / subdir
    b = pd.read_csv(p / "prices_hourly.csv", nrows=CUT, parse_dates=["timestamp", "bar_end"])
    nr = pd.read_csv(p / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
    n = nr[(nr["tradable_from_bar"] <= b["timestamp"].iloc[-1]) & (nr["timestamp"] <= b["bar_end"].iloc[-1])].copy()
    del nr
    bmap = {ts: i for i, ts in enumerate(b["timestamp"])}
    n["bi"] = n["tradable_from_bar"].map(bmap).astype(int)
    n["di"] = n["bi"] // 12
    n["hr"] = n["tradable_from_bar"].dt.hour
    n["sgn"] = np.where(n["sentiment"] == "positive", 1, -1)
    n["k"] = n["category"].str[:4] + "_" + n["window"].str[:3] + np.where(n["sgn"] > 0, "+", "-")
    f = n.pivot_table(index="di", columns="k", values="news_id", aggfunc="size", fill_value=0).reindex(range(DAYS), fill_value=0)
    int_c = [c for c in f.columns if "_int" in c]
    f[int_c] = f[int_c].shift(1, fill_value=0).astype(int)
    days = b["timestamp"].iloc[::12].reset_index(drop=True)
    op, cl = b["open"].astype(float).values, b["close"].astype(float).values
    ret = (cl[11::12] / op[::12] - 1.0) * 1e4
    br = (cl / op - 1.0) * 1e4
    is_new = (days >= pd.Timestamp("2025-01-01")).to_numpy()
    wd = days.dt.dayofweek.to_numpy()
    return dict(b=b, n=n, f=f, op=op, cl=cl, ret=ret, br=br, days=days, is_new=is_new, wd=wd)


P = load("muniquant_qualifier_history")
C = load("muniquant_qualifier_history 4")

# 1. Distribution shift check at 2025-01-01!
print("=== 1. DISTRIBUTION SHIFT CHECK: OLD (<2025) vs NEW (2025..Apr26) ===")
for tnm, T in [("PR", P), ("C4", C)]:
    f = T["f"]; mo, mn = ~T["is_new"], T["is_new"]
    ret_o, ret_n = T["ret"][mo], T["ret"][mn]
    print(f"  {tnm}: old ret mean={ret_o.mean():+.1f} std={ret_o.std():.1f} | new ret mean={ret_n.mean():+.1f} std={ret_n.std():.1f}")
    # Check big shifts in P(k>0) or mean(strength)
    diffs = []
    for k in sorted(f.columns):
        po, pn = (f[k].to_numpy()[mo] > 0).mean(), (f[k].to_numpy()[mn] > 0).mean()
        if abs(pn - po) > 0.05:
            diffs.append(f"{k}:{po:.2f}->{pn:.2f}")
    print(f"    P(flag>0) shifts >0.05: {', '.join(diffs) if diffs else 'NONE'}")

# 2. Check **ALL** presence flags (INVE_pre, ENER_pre, SUPP_aft, etc.) RESIDUALIZED against INVE_pre paired (m+p-1)!
def get_pair(T):
    f = T["f"]
    m = (f["INVE_pre-"].to_numpy() > 0).astype(int)
    p = (f["INVE_pre+"].to_numpy() > 0).astype(int)
    return m, p, m + p - 1

_, _, parP = get_pair(P)
_, _, parC = get_pair(C)
def resid(T, par, mask):
    y = T["ret"][mask]
    x = par[mask]
    beta = np.cov(y, x)[0, 1] / max(np.var(x), 1e-9)
    return y - beta * x

rP_new, rC_new = resid(P, parP, P["is_new"]), resid(C, parC, C["is_new"])
rP_old, rC_old = resid(P, parP, ~P["is_new"]), resid(C, parC, ~C["is_new"])

print("\n=== 2. SINGLE & PRESENCE FEATURES ON RESIDUAL OF `paired` (INVE_pre+ + INVE_pre- - 1) ===")
print("  (PR old/new | C4 old/new) — showing ALL with same sign in 2025+ & min|r|>=0.06")
def feat_dict(T):
    f = T["f"]
    g = lambda c: (f[c].to_numpy() > 0).astype(int) if c in f else np.zeros(DAYS, int)
    d = {}
    for k in ["INVE_pre","INVE_aft","INVE_int","ENER_pre","ENER_aft","ENER_int","SUPP_aft","SUPP_pre","SUPP_int",
              "PHYS_pre","PHYS_aft","PHYS_int","TRAD_pre","TRAD_aft","TRAD_int","GEOP_pre","GEOP_aft","GEOP_int",
              "ANAL_pre","ANAL_aft","ANAL_int","MACR_pre","MACR_aft","PROD_pre","PROD_aft"]:
        kp, km = k+"+", k+"-"
        d[k+"_p"] = g(kp); d[k+"_m"] = g(km)
        d[k+"_both"] = d[k+"_p"] & d[k+"_m"]
        d[k+"_none"] = (1-d[k+"_p"]) & (1-d[k+"_m"])
        d[k+"_xor"] = d[k+"_p"] ^ d[k+"_m"]
        d[k+"_pair"] = d[k+"_p"] + d[k+"_m"] - 1
        d[k+"_net"] = d[k+"_p"] - d[k+"_m"]
        d[k+"_cnt"] = (f[kp].to_numpy() if kp in f else 0) + (f[km].to_numpy() if km in f else 0)
    # Cross-topic presence sums!
    d["core3_open_pres"] = d["INVE_pre_p"]+d["INVE_pre_m"]+d["ENER_pre_p"]+d["ENER_pre_m"]+d["SUPP_aft_p"]+d["SUPP_aft_m"]
    d["ene_sup_pres"] = d["ENER_pre_p"]+d["ENER_pre_m"]+d["SUPP_aft_p"]+d["SUPP_aft_m"]
    d["ene_sup_none_cnt"] = d["ENER_pre_none"]+d["SUPP_aft_none"]
    d["core3_none_cnt"] = d["INVE_pre_none"]+d["ENER_pre_none"]+d["SUPP_aft_none"]
    d["all_open_pres"] = sum(d[k+"_p"]+d[k+"_m"] for k in ["INVE_pre","INVE_aft","ENER_pre","ENER_aft","SUPP_pre","SUPP_aft"])
    d["open_rare_cnt"] = sum(d[k+"_cnt"] for k in ["PHYS_pre","PHYS_aft","TRAD_pre","TRAD_aft","GEOP_pre","GEOP_aft","ANAL_pre","ANAL_aft","MACR_pre","MACR_aft","PROD_pre","PROD_aft"])
    d["geop_trad_agree"] = np.sign(d["GEOP_pre_net"]+d["GEOP_aft_net"]) * np.sign(d["TRAD_pre_net"]+d["TRAD_aft_net"])
    # Also check exact C4 v2 rare timing signals on Practice!
    n = T["n"]
    def hr_sig(cat, hlo, hhi):
        s = n[(n.window=="intraday")&(n.category==cat)&(n.hr>=hlo)&(n.hr<=hhi)].groupby("di")["sgn"].sum().reindex(range(DAYS), fill_value=0).to_numpy()
        return np.sign(np.r_[0, s[:-1]])
    d["anal_14_16_prev"] = hr_sig("ANALYST_RESEARCH", 14, 16)
    d["anal_17_19_prev"] = hr_sig("ANALYST_RESEARCH", 17, 19)
    d["trad_17_19_prev"] = hr_sig("TRADE_POLICY", 17, 19)
    # Price & news-price cross terms
    d["prev_ret"] = np.r_[0.0, T["ret"][:-1]]
    d["prev_abs_ret"] = np.r_[0.0, np.abs(T["ret"][:-1])]
    d["prev_r08"] = np.r_[0.0, T["br"][::12][:-1]]
    return d

DP, DC = feat_dict(P), feat_dict(C)
hits_s = []
for k in DP:
    xp, xc = DP[k].astype(float), DC[k].astype(float)
    if xp[P["is_new"]].std()==0 or xc[C["is_new"]].std()==0: continue
    pn = np.corrcoef(xp[P["is_new"]], rP_new)[0,1]
    cn = np.corrcoef(xc[C["is_new"]], rC_new)[0,1]
    po = np.corrcoef(xp[~P["is_new"]], rP_old)[0,1] if xp[~P["is_new"]].std()>0 else 0
    co = np.corrcoef(xc[~C["is_new"]], rC_old)[0,1] if xc[~C["is_new"]].std()>0 else 0
    if pn * cn > 0 and min(abs(pn), abs(cn)) >= 0.06:
        hits_s.append((min(abs(pn), abs(cn)), k, po, pn, co, cn))
for _, k, po, pn, co, cn in sorted(hits_s, reverse=True)[:35]:
    print(f"  {k:22s} | PR {po:+.3f}/{pn:+.3f} | C4 {co:+.3f}/{cn:+.3f}")

# Check ALL rare-news v2 signals explicitly (even if <0.06 on Practice!)
print("\n=== 2b. CHECK C4 v2 RARE-NEWS SIGNALS ON PRACTICE (OLD vs NEW, raw ret bp!) ===")
for k in ["geop_trad_agree", "anal_14_16_prev", "anal_17_19_prev", "trad_17_19_prev", "INVE_aft_p", "PHYS_pre_net", "PHYS_aft_net", "INVE_int_p"]:
    ps = []
    for tnm, T, D in [("PR", P, DP), ("C4", C, DC)]:
        x = D[k]
        mo, mn = (~T["is_new"])&(x!=0), T["is_new"]&(x!=0)
        vo = (x[mo]*T["ret"][mo]).mean() if mo.sum()>=5 else np.nan
        vn = (x[mn]*T["ret"][mn]).mean() if mn.sum()>=5 else np.nan
        ps.append(f"{tnm} old={vo:+5.1f}({mo.sum():3d}) new={vn:+5.1f}({mn.sum():3d})")
    print(f"  {k:18s} | " + " | ".join(ps))

# 3. 2-way Boolean scan (LOWER threshold 0.07 residual!) among COMMON flags + core3_none / core3_both / wd!
print("\n=== 3. 2-WAY BOOLEAN (AND / XOR / A&~B / ~A&B) ON RESIDUAL OF `paired` (2025+ BOTH TAPES, min|r|>=0.09) ===")
cflags = ["INVE_pre_p","INVE_pre_m","INVE_pre_both","INVE_pre_none",
          "INVE_aft_p","INVE_aft_m","INVE_aft_none",
          "INVE_int_p","INVE_int_m","INVE_int_none",
          "ENER_pre_p","ENER_pre_m","ENER_pre_both","ENER_pre_none",
          "ENER_aft_p","ENER_aft_m","ENER_int_p","ENER_int_m",
          "SUPP_aft_p","SUPP_aft_m","SUPP_aft_both","SUPP_aft_none",
          "SUPP_pre_p","SUPP_pre_m","SUPP_int_p","SUPP_int_m",
          "PHYS_pre_p","PHYS_pre_m","PHYS_aft_p","PHYS_aft_m"]
bhits = []
for i in range(len(cflags)):
    a = cflags[i]
    for j in range(i+1, len(cflags)):
        b = cflags[j]
        if a[:8] == b[:8]: continue
        for op_nm, fn in [("AND", lambda x,y: x&y), ("XOR", lambda x,y: x^y), ("A&~B", lambda x,y: x&(1-y)), ("~A&B", lambda x,y: (1-x)&y)]:
            xp, xc = fn(DP[a], DP[b]), fn(DC[a], DC[b])
            if xp[P["is_new"]].sum() < 20 or xc[C["is_new"]].sum() < 20: continue
            if xp[P["is_new"]].std()==0 or xc[C["is_new"]].std()==0: continue
            rp = np.corrcoef(xp[P["is_new"]], rP_new)[0,1]
            rc = np.corrcoef(xc[C["is_new"]], rC_new)[0,1]
            if rp * rc <= 0: continue
            mr = min(abs(rp), abs(rc))
            if mr >= 0.095:
                rpo = np.corrcoef(xp[~P["is_new"]], rP_old)[0,1] if xp[~P["is_new"]].std()>0 else 0
                rco = np.corrcoef(xc[~C["is_new"]], rC_old)[0,1] if xc[~C["is_new"]].std()>0 else 0
                bhits.append((mr, f"{a} {op_nm} {b}", rpo, rp, rco, rc, int(xp[P["is_new"]].sum()), int(xc[C["is_new"]].sum())))
for mr, nm, rpo, rp, rco, rc, np_, nc_ in sorted(bhits, reverse=True)[:25]:
    print(f"  {nm:34s} | NEW PR={rp:+.3f}({np_:3d}) C4={rc:+.3f}({nc_:3d}) | OLD PR={rpo:+.2f} C4={rco:+.2f}")

# 4. CHECK **ENER_pre_pair** AND **SUPP_aft_pair** AND **INVE_pre_pair** EXACT 3x3 (OLD vs NEW, BOTH TAPES)!
print("\n=== 4. CHECK `Both / Either / Neither` FOR INVE_pre x ENER_pre & INVE_pre x SUPP_aft (2025+ BOTH TAPES) ===")
for nm, k1, k2 in [("INVE_pre x ENER_pre", "INVE_pre", "ENER_pre"), ("INVE_pre x SUPP_aft", "INVE_pre", "SUPP_aft"), ("ENER_pre x SUPP_aft", "ENER_pre", "SUPP_aft")]:
    print(f"  [{nm}] (pair: -1=none, 0=either, +1=both) -> NEW mean bp PR(n) / C4(n)")
    for v1 in (-1, 0, 1):
        row = []
        for v2 in (-1, 0, 1):
            mp = P["is_new"] & (DP[k1+"_pair"]==v1) & (DP[k2+"_pair"]==v2)
            mc = C["is_new"] & (DC[k1+"_pair"]==v1) & (DC[k2+"_pair"]==v2)
            sp = f"{P['ret'][mp].mean():+4.0f}({mp.sum():2d})" if mp.sum()>=5 else f" n/a({mp.sum():2d})"
            sc = f"{C['ret'][mc].mean():+4.0f}({mc.sum():2d})" if mc.sum()>=5 else f" n/a({mc.sum():2d})"
            row.append(f"{v2:+d}:{sp}/{sc}")
        print(f"    {k1[:4]}={v1:+d} | " + " | ".join(row))

# 5. **WAIT**: CHECK **EXACT** `paired` vs `negative` vs `BOTH/NEITHER` + `INVE_aft+` + `PHYS` + `INVE_int+` ON BOTH TAPES!
# Compute exact hourly Sharpe (L0 & L1, 2.5bp/side) separately for OLD (<2025) & NEW (2025..Apr26)!
print("\n=== 5. FULL HOURLY SHARPE COMPARISON ON BOTH TAPES (OLD <2025 vs NEW 2025..Apr26, L0 / L1, 2.5bp/side) ===")
def eval_tape(T, q_d, fee=2.5, lag=0):
    q = np.repeat(np.clip(np.asarray(q_d, int), -2, 2), 12)
    q_s = np.roll(q, lag)
    if lag > 0: q_s[:lag] = 0
    hr = q_s * (T["cl"]/T["op"] - 1.0) - np.abs(q_s - np.r_[0, q_s[:-1]]) * (fee * 1e-4)
    is_new_h = np.repeat(T["is_new"], 12)
    sf = lambda a: float(np.mean(a)/np.std(a,ddof=1)*ANN) if np.std(a,ddof=1)>0 else np.nan
    return sf(hr[~is_new_h]), sf(hr[is_new_h]), sf(hr)

def make_cands(T, D):
    m, p, par = get_pair(T)
    g = 2*m - 1
    j = D["INVE_aft_p"]
    w = D["INVE_int_p"]
    d = D["PHYS_pre_net"] + D["PHYS_aft_net"]
    d = np.sign(d)
    u = D["PHYS_pre_net"]
    ene_none = D["ENER_pre_none"]
    sup_none = D["SUPP_aft_none"]
    ene_pair = D["ENER_pre_pair"]
    sup_pair = D["SUPP_aft_pair"]
    gt = D["geop_trad_agree"]
    ic = np.where(w==1, np.minimum(np.clip(g+j-d,-2,2), 0), np.clip(g+j-d,-2,2))
    def veto(q): return np.where(w==1, np.minimum(np.clip(q,-2,2), 0), np.clip(q,-2,2))
    return {
        "negative (2m-1)": g,
        "paired (m+p-1)": par,
        "paired_both_vs_none (m+p-1)": par,
        "ic_bench (g+j-d, veto)": ic,
        "paired+j-d (veto)": veto(par + j - d),
        "paired+j-d (no_veto)": par + j - d,
        "paired+j-d+gt (veto)": veto(par + j - d + gt),
        "blend(g+par)+j-d (veto)": veto(g + par + j - d),
        "2*par+g+j-d (veto)": veto(2*par + g + j - d),
        "ic + gt": np.clip(ic + gt, -2, 2),
        "ic + anal_1416": np.clip(ic + D["anal_14_16_prev"], -2, 2),
        "ic - ene_none": np.clip(ic - ene_none, -2, 2),
        "ic + ene_sup_pair": np.clip(ic + ene_pair + sup_pair, -2, 2),
        "core3_pair_sum (no veto)": np.clip(par + ene_pair + sup_pair, -2, 2),
        "paired - INVE_pre_none (2*p+2*m)": np.clip(2*par, -2, 2),
        "paired_no_pos1 (both=1,none=-1)": np.where(D["INVE_pre_both"]==1, 1, np.where(D["INVE_pre_none"]==1, -1, 0)),
        "paired_strict+j-d (veto)": veto(np.where(D["INVE_pre_both"]==1, 1, np.where(D["INVE_pre_none"]==1, -1, 0)) + j - d),
        "paired+j-d+ene_pair": veto(par + j - d + ene_pair),
        "core3_cnt_centered": np.clip(D["core3_open_pres"] - 4, -2, 2),
        "paired + INVE_int_none - w": veto(par + D["INVE_int_none"]),
        "ic + (ENE_int-)": np.clip(ic + D["ENER_int_m"], -2, 2),
        "ic + (ENER_int-) veto": veto(g + j - d + D["ENER_int_m"]),
        "ic + (INVE_pre_both)": np.clip(ic + D["INVE_pre_both"], -2, 2),
        "veto(g+par+j)": veto(g + par + j),
        "paired+j-u (PHYS_pre veto)": veto(par + j - u),
    }

CP = make_cands(P, DP)
CC = make_cands(C, DC)
print(f"  {'rule':32s} | {'PR old/new(L0)':14s} {'PR L1 new':9s} | {'C4 old/new(L0)':14s} {'C4 L1 new':9s} | {'min_new_L1':10s}")
for k in CP:
    po0, pn0, _ = eval_tape(P, CP[k], 2.5, 0)
    _, pn1, _ = eval_tape(P, CP[k], 2.5, 1)
    co0, cn0, _ = eval_tape(C, CC[k], 2.5, 0)
    _, cn1, _ = eval_tape(C, CC[k], 2.5, 1)
    print(f"  {k:32s} | {po0:+5.2f}/{pn0:+5.2f}     {pn1:+5.2f}     | {co0:+5.2f}/{cn0:+5.2f}     {cn1:+5.2f}     | {min(pn1, cn1):+6.2f}")

# 6. **TIME-OF-DAY & INTRADAY `08:00` CHECK ON `Both` vs `Neither` IN 2025+ (BOTH TAPES)**
print("\n=== 6. TIME-OF-DAY PROFILE OF `INVE_pre` (BOTH vs NEITHER) & `ENER_pre` / `SUPP_aft` IN 2025+ ===")
for lbl, key in [("INVE_pre_both", "INVE_pre_both"), ("INVE_pre_none", "INVE_pre_none"), ("INVE_aft_p", "INVE_aft_p"), ("INVE_int_p", "INVE_int_p"), ("ENER_int_m", "ENER_int_m"), ("SUPP_int_m", "SUPP_int_m")]:
    for tnm, T, D in [("PR", P, DP), ("C4", C, DC)]:
        rm = T["br"].reshape(-1, 12)
        m = T["is_new"] & (D[key] == 1)
        if m.sum() >= 5:
            print(f"  {lbl:14s} {tnm}(n={m.sum():3d}): " + " ".join(f"{h+8:02d}:{rm[m,h].mean():+4.0f}" for h in range(12)))
PY