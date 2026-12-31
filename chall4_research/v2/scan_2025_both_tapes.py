"""Cross-tape nonlinear interaction scan: Practice vs Challenge 4 (DEV ONLY <= 2026-04-24).
Focus: 2025-01-01..2026-04-24 (new era) contrasted against 2020-12-18..2024-12-31 (old era).
Strictly excludes C4 final 2,040 bars.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = (Path(__file__).resolve().parents[2] / "practice_chall")
CUT = 16752  # 2026-04-24 19:00 exact cutoff on BOTH tapes for apples-to-apples comparison!


def load_tape(subdir: str):
    p = ROOT / subdir
    b = pd.read_csv(p / "prices_hourly.csv", nrows=CUT, parse_dates=["timestamp", "bar_end"])
    n_raw = pd.read_csv(p / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
    n = n_raw[(n_raw["tradable_from_bar"] <= b["timestamp"].iloc[-1]) & (n_raw["timestamp"] <= b["bar_end"].iloc[-1])].copy()
    del n_raw
    bmap = {ts: i for i, ts in enumerate(b["timestamp"])}
    n["bi"] = n["tradable_from_bar"].map(bmap).astype(int)
    n["di"] = n["bi"] // 12
    n["sgn"] = np.where(n["sentiment"] == "positive", 1, -1)
    n["k"] = n["category"].str[:4] + "_" + n["window"].str[:3] + np.where(n["sgn"] > 0, "+", "-")
    n_days = CUT // 12
    f = n.pivot_table(index="di", columns="k", values="news_id", aggfunc="size", fill_value=0).reindex(range(n_days), fill_value=0)
    # Shift intraday columns by +1 day so row d ONLY sees day d-1 intraday!
    int_cols = [c for c in f.columns if "_int" in c]
    f[int_cols] = f[int_cols].shift(1, fill_value=0).astype(int)
    days = b["timestamp"].iloc[::12].reset_index(drop=True)
    op = b["open"].astype(float).values
    cl = b["close"].astype(float).values
    ret = (cl[11::12] / op[::12] - 1.0) * 1e4
    br = (cl / op - 1.0) * 1e4
    vol = b["volume_lots"].astype(float).values
    is_new = (days >= pd.Timestamp("2025-01-01")).to_numpy()
    wd = days.dt.dayofweek.to_numpy()
    return dict(b=b, n=n, f=f, ret=ret, br=br, vol=vol, days=days, is_new=is_new, wd=wd, op=op, cl=cl)


P = load_tape("muniquant_qualifier_history")
C = load_tape("muniquant_qualifier_history 4")
print(f"Loaded Practice: {len(P['ret'])}d (old={(~P['is_new']).sum()}, new={P['is_new'].sum()}) | "
      f"C4 dev: {len(C['ret'])}d (old={(~C['is_new']).sum()}, new={C['is_new'].sum()})")
print(f"Cutoff: Practice {P['b']['timestamp'].iloc[-1]} | C4 {C['b']['timestamp'].iloc[-1]}")

# 1. CRITICAL: BOTH vs POS-ONLY vs NEG-ONLY vs NEITHER — AND PURE COUNT (2+ same-sign vs 1+1 mixed vs 1 vs 0)
print("\n=== 1. PRESENCE LOGIC (BOTH / NEG-ONLY / POS-ONLY / NEITHER) — OLD (<2025) vs NEW (2025..Apr26) ===")
core_keys = ["INVE_pre", "INVE_aft", "INVE_int", "ENER_pre", "ENER_aft", "ENER_int", "SUPP_aft", "SUPP_pre", "SUPP_int"]
for k in core_keys:
    kp, km = k + "+", k + "-"
    print(f"\n  [{k}]")
    for lbl, fn in [
        ("Neither (0,0)", lambda f: (f[kp]==0) & (f[km]==0)),
        ("PosOnly (+,0)", lambda f: (f[kp]>0) & (f[km]==0)),
        ("NegOnly (0,-)", lambda f: (f[kp]==0) & (f[km]>0)),
        ("Both    (+,-)", lambda f: (f[kp]>0) & (f[km]>0)),
        ("2+Pos,0Neg   ", lambda f: (f[kp]>=2) & (f[km]==0)),
        ("0Pos,2+Neg   ", lambda f: (f[kp]==0) & (f[km]>=2)),
        ("1Pos,0Neg    ", lambda f: (f[kp]==1) & (f[km]==0)),
        ("0Pos,1Neg    ", lambda f: (f[kp]==0) & (f[km]==1)),
    ]:
        parts = []
        for tnm, T in [("PR", P), ("C4", C)]:
            if kp not in T["f"] or km not in T["f"]:
                parts.append(f"{tnm}:n/a"); continue
            m = fn(T["f"]).to_numpy()
            mo, mn = m & (~T["is_new"]), m & T["is_new"]
            so = f"{T['ret'][mo].mean():+5.1f}({mo.sum():3d})" if mo.sum() >= 5 else f"  n/a({mo.sum():2d})"
            sn = f"{T['ret'][mn].mean():+5.1f}({mn.sum():3d})" if mn.sum() >= 5 else f"  n/a({mn.sum():2d})"
            parts.append(f"{tnm} old={so} new={sn}")
        print(f"    {lbl} | " + " | ".join(parts))

# 2. TEST TOTAL OPENING COUNT & TOTAL COUNT PER (CAT, WIN) -> RET ON BOTH TAPES!
print("\n=== 2. TOTAL HEADLINE COUNT (pos+neg) & ABS(net) & MIXED/CONFLICT -> corr(ret) OLD vs NEW ===")
for k in core_keys + ["PHYS_pre", "PHYS_aft", "PHYS_int", "TRAD_pre", "TRAD_aft", "GEOP_pre", "GEOP_aft", "ANAL_pre", "ANAL_aft", "MACR_pre", "PROD_pre"]:
    kp, km = k + "+", k + "-"
    row = []
    show = False
    for nm_feat, fn in [
        ("cnt", lambda f: f[kp]+f[km]),
        ("net", lambda f: f[kp]-f[km]),
        ("both", lambda f: ((f[kp]>0)&(f[km]>0)).astype(float)),
        ("none", lambda f: ((f[kp]==0)&(f[km]==0)).astype(float)),
        ("xor", lambda f: ((f[kp]>0)^(f[km]>0)).astype(float)),
    ]:
        vals = []
        cs = []
        for T in (P, C):
            x = fn(T["f"]).to_numpy(float)
            mo, mn = ~T["is_new"], T["is_new"]
            co = np.corrcoef(x[mo], T["ret"][mo])[0,1] if np.std(x[mo])>0 else 0.0
            cn = np.corrcoef(x[mn], T["ret"][mn])[0,1] if np.std(x[mn])>0 else 0.0
            vals.append(f"{co:+.2f}/{cn:+.2f}")
            cs.append((co, cn))
        # highlight if BOTH tapes agree in 2025+ with |r| >= 0.08!
        if cs[0][1] * cs[1][1] > 0 and min(abs(cs[0][1]), abs(cs[1][1])) >= 0.08:
            show = True
            row.append(f"{nm_feat}:{vals[0]}|{vals[1]}*")
        elif abs(cs[0][0] - cs[0][1]) > 0.15 and abs(cs[1][0] - cs[1][1]) > 0.15:
            show = True
            row.append(f"{nm_feat}:{vals[0]}|{vals[1]}")
    if show:
        print(f"  {k:9s} (PR o/n | C4 o/n): " + "  ".join(row))

# 3. SYSTEMATIC 2-WAY BOOLEAN INTERACTION SCAN AMONG COMMON FLAGS (2025+ BOTH TAPES, SAME SIGN!)
print("\n=== 3. SYSTEMATIC 2-WAY BOOLEAN (AND / XOR / DIFF) SCAN — REPLICATING ON BOTH TAPES IN 2025+ ===")
def make_flags(T):
    f = T["f"]
    g = lambda c: (f[c].to_numpy() > 0).astype(int) if c in f else np.zeros(len(T["ret"]), int)
    d = {}
    for k in ["INVE_pre", "INVE_aft", "INVE_int", "ENER_pre", "ENER_aft", "ENER_int", "SUPP_aft", "SUPP_pre", "SUPP_int", "PHYS_pre", "PHYS_aft"]:
        d[k+"+"] = g(k+"+")
        d[k+"-"] = g(k+"-")
        d[k+"_both"] = d[k+"+"] & d[k+"-"]
        d[k+"_none"] = (1 - d[k+"+"]) & (1 - d[k+"-"])
        d[k+"_any"] = d[k+"+"] | d[k+"-"]
    for i, dn in enumerate(["Mon","Tue","Wed","Thu","Fri"]):
        d["wd_"+dn] = (T["wd"] == i).astype(int)
    # Add prev day return sign & 08:00? No, keep daily causal at 08:00!
    d["r_prev+"] = np.r_[0, (T["ret"][:-1] > 0).astype(int)]
    return d

FP = make_flags(P)
FC = make_flags(C)
flag_names = [k for k in FP if k.endswith(("+", "-", "_both", "_none")) and not k.startswith("wd_") and k != "r_prev+"]
hits = []
for i in range(len(flag_names)):
    a = flag_names[i]
    for j in range(i + 1, len(flag_names)):
        b = flag_names[j]
        if a[:8] == b[:8]: continue
        for op_nm, fn in [("AND", lambda x,y: x&y), ("XOR", lambda x,y: x^y), ("A&~B", lambda x,y: x&(1-y)), ("~A&B", lambda x,y: (1-x)&y)]:
            xp = fn(FP[a], FP[b]); xc = fn(FC[a], FC[b])
            mp_n, mc_n = P["is_new"], C["is_new"]
            mp_o, mc_o = ~mp_n, ~mc_n
            if xp[mp_n].std()==0 or xc[mc_n].std()==0: continue
            if xp[mp_n].sum() < 25 or xc[mc_n].sum() < 25: continue
            cp_n = np.corrcoef(xp[mp_n], P["ret"][mp_n])[0,1]
            cc_n = np.corrcoef(xc[mc_n], C["ret"][mc_n])[0,1]
            if cp_n * cc_n <= 0: continue
            min_r = min(abs(cp_n), abs(cc_n))
            if min_r >= 0.125:
                cp_o = np.corrcoef(xp[mp_o], P["ret"][mp_o])[0,1] if xp[mp_o].std()>0 else 0
                cc_o = np.corrcoef(xc[mc_o], C["ret"][mc_o])[0,1] if xc[mc_o].std()>0 else 0
                # Residualize against INVE_pre both & none!
                def res_corr(T, x, m):
                    inv_b = (T["f"]["INVE_pre+"].to_numpy()>0) & (T["f"]["INVE_pre-"].to_numpy()>0)
                    inv_n = (T["f"]["INVE_pre+"].to_numpy()==0) & (T["f"]["INVE_pre-"].to_numpy()==0)
                    inv_m = (T["f"]["INVE_pre-"].to_numpy()>0)
                    X = np.column_stack([np.ones(m.sum()), inv_b[m], inv_n[m], inv_m[m]])
                    y = T["ret"][m]
                    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
                    ry = y - X @ beta
                    return np.corrcoef(x[m], ry)[0,1]
                rp = res_corr(P, xp, mp_n); rc = res_corr(C, xc, mc_n)
                hits.append((min(abs(rp), abs(rc)), f"{a} {op_nm} {b}", cp_n, cc_n, cp_o, cc_o, rp, rc, int(xp[mp_n].sum()), int(xc[mc_n].sum())))

print("  [Sorted by MIN |residual corr vs INVE_pre| across BOTH tapes in 2025+:]")
for mr, nm, cpn, ccn, cpo, cco, rp, rc, np_, nc_ in sorted(hits, reverse=True)[:25]:
    if mr >= 0.06:
        print(f"    {nm:34s} | NEW PR={cpn:+.3f}({np_:3d}) C4={ccn:+.3f}({nc_:3d}) | RES PR={rp:+.3f} C4={rc:+.3f} | OLD PR={cpo:+.2f} C4={cco:+.2f}")

# 4. CHECK **EXACT** `ENER_pre` / `SUPP_aft` / `INVE_pre` / `INVE_aft` x WEEKDAY IN 2025+ vs <2025 ON BOTH TAPES!
print("\n=== 4. WEEKDAY x COMMON FLAGS (BOTH TAPES, 2025+ vs <2025) — DID Thu/Fri SHIFT OR FLIP?! ===")
for k in ["INVE_pre+", "INVE_pre-", "INVE_pre_both", "INVE_pre_none", "INVE_aft+", "ENER_pre+", "ENER_pre-", "ENER_pre_both", "ENER_pre_none", "SUPP_aft+", "SUPP_aft-", "SUPP_aft_both", "SUPP_aft_none", "ENER_aft-", "SUPP_pre-", "INVE_int+", "ENER_int-", "SUPP_int-"]:
    line_parts = []
    any_hit = False
    for i, dn in enumerate(["Mon","Tue","Wed","Thu","Fri"]):
        mp_n, mc_n = P["is_new"] & (P["wd"]==i), C["is_new"] & (C["wd"]==i)
        mp_o, mc_o = (~P["is_new"]) & (P["wd"]==i), (~C["is_new"]) & (C["wd"]==i)
        xp, xc = FP[k], FC[k]
        cpn = np.corrcoef(xp[mp_n], P["ret"][mp_n])[0,1] if xp[mp_n].std()>0 else 0
        ccn = np.corrcoef(xc[mc_n], C["ret"][mc_n])[0,1] if xc[mc_n].std()>0 else 0
        cpo = np.corrcoef(xp[mp_o], P["ret"][mp_o])[0,1] if xp[mp_o].std()>0 else 0
        cco = np.corrcoef(xc[mc_o], C["ret"][mc_o])[0,1] if xc[mc_o].std()>0 else 0
        if (cpn*ccn>0 and min(abs(cpn),abs(ccn))>=0.14) or (cpo*cco>0 and min(abs(cpo),abs(cco))>=0.20):
            any_hit = True
        line_parts.append(f"{dn}:{cpo:+.2f}/{cco:+.2f}->{cpn:+.2f}/{ccn:+.2f}")
    if any_hit:
        print(f"  {k:14s} (oldP/C->newP/C) | " + " | ".join(line_parts))

# 5. CHECK **EXACT** `COUNT` OF `INVE_pre` (`0,1,2,3+`), `ENER_pre`, `SUPP_aft`, `ALL_OPEN` IN 2025+ vs <2025!
print("\n=== 5. PURE COUNT vs BOTH/NEITHER DISAMBIGUATION FOR INVE_pre, ENER_pre, SUPP_aft (2025+ BOTH TAPES) ===")
for k in ["INVE_pre", "ENER_pre", "SUPP_aft"]:
    kp, km = k+"+", k+"-"
    print(f"  [{k}]: (n_pos, n_neg) -> OLD / NEW mean bp")
    for lbl, fn in [
        ("cnt=0 (0,0) ", lambda f: (f[kp]+f[km])==0),
        ("cnt=1 (1,0) ", lambda f: (f[kp]==1)&(f[km]==0)),
        ("cnt=1 (0,1) ", lambda f: (f[kp]==0)&(f[km]==1)),
        ("cnt=2 (2,0) ", lambda f: (f[kp]==2)&(f[km]==0)),
        ("cnt=2 (0,2) ", lambda f: (f[kp]==0)&(f[km]==2)),
        ("cnt=2 (1,1) ", lambda f: (f[kp]==1)&(f[km]==1)),
        ("cnt>=3 mixed", lambda f: ((f[kp]+f[km])>=3)&(f[kp]>0)&(f[km]>0)),
        ("cnt>=3 pure ", lambda f: ((f[kp]+f[km])>=3)&((f[kp]==0)|(f[km]==0))),
        ("cnt>=2 ANY  ", lambda f: (f[kp]+f[km])>=2),
    ]:
        ps = []
        for tnm, T in [("PR", P), ("C4", C)]:
            m = fn(T["f"]).to_numpy()
            mo, mn = m & (~T["is_new"]), m & T["is_new"]
            so = f"{T['ret'][mo].mean():+5.1f}({mo.sum():3d})" if mo.sum()>=5 else f"  n/a({mo.sum():2d})"
            sn = f"{T['ret'][mn].mean():+5.1f}({mn.sum():3d})" if mn.sum()>=5 else f"  n/a({mn.sum():2d})"
            ps.append(f"{tnm} {so} / {sn}")
        print(f"    {lbl} | " + " | ".join(ps))

# 6. CHECK **CONDITIONAL** `ENER_pre`, `SUPP_aft`, `INVE_pre` x `TIME OF DAY` (`08:00`, `09..11`, `12..14`, `15..17`, `18..19`)
print("\n=== 6. TIME-OF-DAY & PRICE/VOL/RETURN CONDITIONING (BOTH TAPES, 2025+ vs <2025) ===")
for tnm, T in [("PR", P), ("C4", C)]:
    rm = T["br"].reshape(-1, 12)
    vm = T["vol"].reshape(-1, 12)
    print(f"  {tnm} HOUR MEAN bp (old / new): " + " ".join(f"{h+8:02d}:{rm[~T['is_new'],h].mean():+4.1f}/{rm[T['is_new'],h].mean():+4.1f}" for h in range(12)))
    print(f"  {tnm} HOUR VOL     (old / new): " + " ".join(f"{h+8:02d}:{vm[~T['is_new'],h].mean():4.1f}/{vm[T['is_new'],h].mean():4.1f}" for h in range(12)))

# Check hour->next-hour & cum->rem across BOTH tapes in 2025+!
print("\n  CUM(08..h) -> REM(h+1..19) corr (PR old/new | C4 old/new):")
rmP, rmC = P["br"].reshape(-1, 12), C["br"].reshape(-1, 12)
for hi in [0, 1, 2, 3, 5, 6, 8, 9, 10]:
    p1o = np.corrcoef(rmP[~P["is_new"], :hi+1].sum(1), rmP[~P["is_new"], hi+1:].sum(1))[0,1]
    p1n = np.corrcoef(rmP[P["is_new"], :hi+1].sum(1), rmP[P["is_new"], hi+1:].sum(1))[0,1]
    c1o = np.corrcoef(rmC[~C["is_new"], :hi+1].sum(1), rmC[~C["is_new"], hi+1:].sum(1))[0,1]
    c1n = np.corrcoef(rmC[C["is_new"], :hi+1].sum(1), rmC[C["is_new"], hi+1:].sum(1))[0,1]
    print(f"    08..{hi+8:02d} -> {hi+9:02d}..19 | PR {p1o:+.2f}/{p1n:+.2f} | C4 {c1o:+.2f}/{c1n:+.2f}")

# Check **ALL 12** `r[h]` vs `r[h+1..19]` & `prev_day -> today` & `weekday mean bp` & `total news count` & `volume`!
print("\n=== 7. LARGE PRICE / VOLUME / NEWS-VOLUME / CALENDAR EFFECTS (BOTH TAPES, 2025+ vs <2025) ===")
for nm, fn in [
    ("tot_open_cnt", lambda T: T["f"].filter(regex="_pre|_aft").sum(1).to_numpy(float)),
    ("tot_prev_in_cnt", lambda T: T["f"].filter(regex="_int").sum(1).to_numpy(float)),
    ("core_open_cnt", lambda T: T["f"].filter(regex="(INVE|ENER|SUPP)_(pre|aft)").sum(1).to_numpy(float)),
    ("rare_open_cnt", lambda T: T["f"].filter(regex="(PHYS|TRAD|GEOP|ANAL|MACR|PROD)_(pre|aft)").sum(1).to_numpy(float)),
    ("prev_day_ret", lambda T: np.r_[0.0, T["ret"][:-1]]),
    ("prev_5d_ret", lambda T: pd.Series(T["ret"]).rolling(5).sum().shift(1).fillna(0).to_numpy()),
    ("prev_20d_ret", lambda T: pd.Series(T["ret"]).rolling(20).sum().shift(1).fillna(0).to_numpy()),
    ("prev_60d_ret", lambda T: pd.Series(T["ret"]).rolling(60).sum().shift(1).fillna(0).to_numpy()),
    ("prev_vol_d", lambda T: np.r_[0.0, T["vol"].reshape(-1,12).sum(1)[:-1]]),
    ("prev_abs_r", lambda T: np.r_[0.0, np.abs(T["ret"][:-1])]),
    ("prev_r19", lambda T: np.r_[0.0, T["br"].reshape(-1,12)[:,11][:-1]]),
    ("is_Mon", lambda T: (T["wd"]==0).astype(float)),
    ("is_Tue", lambda T: (T["wd"]==1).astype(float)),
    ("is_Wed", lambda T: (T["wd"]==2).astype(float)),
    ("is_Thu", lambda T: (T["wd"]==3).astype(float)),
    ("is_Fri", lambda T: (T["wd"]==4).astype(float)),
    ("prev_in_cnt_diff_op", lambda T: T["f"].filter(regex="_pre|_aft").sum(1).to_numpy(float) - T["f"].filter(regex="_int").sum(1).to_numpy(float)),
    ("vol_ratio_prev1/20", lambda T: (pd.Series(T["vol"].reshape(-1,12).sum(1)).shift(1) / pd.Series(T["vol"].reshape(-1,12).sum(1)).rolling(20).mean().shift(1)).fillna(1).to_numpy()),
    ("rv5_prev", lambda T: pd.Series(T["ret"]).rolling(5).std().shift(1).fillna(0).to_numpy()),
    ("dom<=5", lambda T: (T["days"].dt.day<=5).to_numpy(float)),
    ("dom>=25", lambda T: (T["days"].dt.day>=25).to_numpy(float)),
]:
    xp, xc = fn(P), fn(C)
    po = np.corrcoef(xp[~P["is_new"]], P["ret"][~P["is_new"]])[0,1]
    pn = np.corrcoef(xp[P["is_new"]], P["ret"][P["is_new"]])[0,1]
    co = np.corrcoef(xc[~C["is_new"]], C["ret"][~C["is_new"]])[0,1]
    cn = np.corrcoef(xc[C["is_new"]], C["ret"][C["is_new"]])[0,1]
    if (pn*cn>0 and min(abs(pn),abs(cn))>=0.07) or (po*co>0 and min(abs(po),abs(co))>=0.07):
        print(f"  {nm:20s} | PR {po:+.3f}/{pn:+.3f} | C4 {co:+.3f}/{cn:+.3f}")

# 8. CHECK **EXACT** `abs(ret)` / `VOLATILITY` & **LARGEST 2025+ MOVES** ON BOTH TAPES!
print("\n=== 8. LARGEST 10 |ret| DAYS IN 2025+ — WHAT HEADLINES WERE PRESENT?! ===")
for tnm, T in [("PR", P), ("C4", C)]:
    idx = np.flatnonzero(T["is_new"])
    top = idx[np.argsort(-np.abs(T["ret"][idx]))[:10]]
    print(f"  [{tnm} top-10 |ret| days in 2025..Apr26]")
    for i in top:
        row = T["f"].iloc[i]
        ip, im = int(row.get("INVE_pre+",0)), int(row.get("INVE_pre-",0))
        ep, em = int(row.get("ENER_pre+",0)), int(row.get("ENER_pre-",0))
        sp, sm = int(row.get("SUPP_aft+",0)), int(row.get("SUPP_aft-",0))
        ia = int(row.get("INVE_aft+",0))
        wd_s = ["Mon","Tue","Wed","Thu","Fri"][T["wd"][i]]
        # Also note rare cats present at open!
        rare_s = " ".join(c for c in ["GEOP_pre+","GEOP_pre-","GEOP_aft+","GEOP_aft-","TRAD_pre+","TRAD_pre-","TRAD_aft+","TRAD_aft-","PHYS_pre+","PHYS_pre-","PHYS_aft+","PHYS_aft-","ANAL_pre+","ANAL_pre-","ANAL_aft+","ANAL_aft-","MACR_pre+","MACR_pre-","MACR_aft+","MACR_aft-","PROD_pre+","PROD_pre-","PROD_aft+","PROD_aft-"] if row.get(c,0)>0)
        print(f"    {T['days'].iloc[i].date()} ({wd_s}) ret={T['ret'][i]:+6.1f}bp | INV({ip}+,{im}-,ac+{ia}) ENE({ep}+,{em}-) SUP({sp}+,{sm}-) | {rare_s}")

# 9. CHECK **EXACT** `tot_ret` OF `INVE_pre+` & `INVE_pre-` & `ENER_pre` & `SUPP_aft` BY `YEAR` ON PRACTICE TOO!
print("\n=== 9. YEAR-BY-YEAR: `Both - Neither` vs `Neg - Pos` vs `Thu SUP_aft` vs `Fri ENE_pre` (BOTH TAPES) ===")
for tnm, T in [("PR", P), ("C4", C)]:
    yrs = T["days"].dt.year.to_numpy()
    f = T["f"]
    both = ((f["INVE_pre+"]>0)&(f["INVE_pre-"]>0)).to_numpy()
    neg1 = ((f["INVE_pre+"]==0)&(f["INVE_pre-"]>0)).to_numpy()
    pos1 = ((f["INVE_pre+"]>0)&(f["INVE_pre-"]==0)).to_numpy()
    none = ((f["INVE_pre+"]==0)&(f["INVE_pre-"]==0)).to_numpy()
    print(f"  [{tnm}]")
    for yr in range(2021, 2027):
        m = yrs == yr
        print(f"    {yr}: both={T['ret'][m&both].mean():+5.1f}({(m&both).sum():2d}) neg1={T['ret'][m&neg1].mean():+5.1f}({(m&neg1).sum():2d}) "
              f"pos1={T['ret'][m&pos1].mean():+5.1f}({(m&pos1).sum():2d}) none={T['ret'][m&none].mean():+5.1f}({(m&none).sum():2d}) | "
              f"cnt={T['ret'][m].mean():+4.1f}")
PY