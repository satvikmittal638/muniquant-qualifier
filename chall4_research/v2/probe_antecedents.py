"""Test whether earlier headlines, arrival depletion/hazards, or prices predict
future important inventory/policy news on BOTH histories (Practice & Challenge 4).
Respects tradable_from_bar; treats 08:00 (after_close + pre_open) as one atomic batch.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "practice_chall"
ANN = np.sqrt(252 * 12)


def load(subdir: str):
    p = ROOT / subdir
    b = pd.read_csv(p / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"])
    nr = pd.read_csv(p / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
    n = nr[nr["tradable_from_bar"].isin(set(b["timestamp"]))].copy()
    bmap = {ts: i for i, ts in enumerate(b["timestamp"])}
    n["bi"] = n["tradable_from_bar"].map(bmap).astype(int)
    n["di"] = n["bi"] // 12
    n["hr"] = n["bi"] % 12 + 8  # 8..19
    n["sgn"] = np.where(n["sentiment"] == "positive", 1, -1)
    n["k"] = n["category"].str[:4] + "_" + n["window"].str[:3] + np.where(n["sgn"] > 0, "+", "-")
    days = len(b) // 12
    # Daily count table (NO shift here; we shift explicitly when forecasting!)
    f = n.pivot_table(index="di", columns="k", values="news_id", aggfunc="size", fill_value=0).reindex(range(days), fill_value=0)
    # Hourly count cube for intraday keys: dict[(cat, sgn)] -> (days, 12)
    cube = {}
    for cat in sorted(n["category"].unique()):
        for sg in (-1, 1):
            m = (n["category"] == cat) & (n["sgn"] == sg) & (n["window"] == "intraday")
            arr = np.zeros((days, 12), dtype=int)
            sub = n.loc[m]
            np.add.at(arr, (sub["di"].values, sub["bi"].values % 12), 1)
            cube[(cat[:4], sg)] = arr
    tot_in_h = np.zeros((days, 12), dtype=int)
    sub_in = n.loc[n["window"] == "intraday"]
    np.add.at(tot_in_h, (sub_in["di"].values, sub_in["bi"].values % 12), 1)

    op = b["open"].astype(float).values.reshape(days, 12)
    cl = b["close"].astype(float).values.reshape(days, 12)
    vol = b["volume_lots"].astype(float).values.reshape(days, 12)
    ret_d = (cl[:, 11] / op[:, 0] - 1.0) * 1e4
    br = (cl / op - 1.0) * 1e4
    ts_d = b["timestamp"].iloc[::12].reset_index(drop=True)
    return dict(b=b, n=n, f=f, cube=cube, tot_in_h=tot_in_h, op=op, cl=cl, vol=vol,
                ret_d=ret_d, br=br, ts_d=ts_d, days=days, wd=ts_d.dt.dayofweek.to_numpy())


P = load("muniquant_qualifier_history")
C = load("muniquant_qualifier_history 4")
print(f"Loaded Practice: {P['days']}d ({len(P['n'])} news) | C4: {C['days']}d ({len(C['n'])} news)")

# ------------------------------------------------------------------
# 1. DISPERSION / QUOTA / HAZARD CHECK (Fano factor = var / mean!)
# ------------------------------------------------------------------
print("\n=== 1. DAILY COUNT DISPERSION (Fano = var/mean; <1 = quota/depletion, >1 = burst/cluster) ===")
for k in ["INVE_pre-","INVE_pre+","INVE_aft+","INVE_aft-","INVE_int+","INVE_int-",
          "ENER_pre+","ENER_pre-","ENER_aft+","ENER_int-","SUPP_aft+","SUPP_aft-","SUPP_int-",
          "TRAD_pre+","TRAD_pre-","GEOP_aft+","GEOP_aft-","PHYS_pre+","PHYS_pre-"]:
    ps = []
    for tnm, T in [("PR", P), ("C4", C)]:
        v = T["f"][k].to_numpy(float) if k in T["f"] else np.zeros(T["days"])
        ac1 = np.corrcoef(v[:-1], v[1:])[0, 1] if v.std() > 0 else 0
        ps.append(f"{tnm}:mu={v.mean():.2f},F={v.var()/max(v.mean(),1e-9):.2f},ac1={ac1:+.3f}")
    print(f"  {k:10s} | " + " | ".join(ps))
# Total intraday & total opening count Fano!
for nm, fn in [
    ("tot_open", lambda T: T["f"].filter(regex="_pre|_aft").sum(axis=1).to_numpy(float)),
    ("tot_intra", lambda T: T["tot_in_h"].sum(axis=1).astype(float)),
    ("tot_day", lambda T: T["f"].sum(axis=1).to_numpy(float)),
]:
    ps = []
    for tnm, T in [("PR", P), ("C4", C)]:
        v = fn(T)
        ac1 = np.corrcoef(v[:-1], v[1:])[0, 1]
        ps.append(f"{tnm}:mu={v.mean():.2f},var={v.var():.2f},F={v.var()/v.mean():.2f},min/max={int(v.min())}/{int(v.max())},ac1={ac1:+.3f}")
    print(f"  {nm:10s} | " + " | ".join(ps))

# ------------------------------------------------------------------
# 2. WITHIN-DAY ARRIVAL HAZARD / DEPLETION: early (09..h) -> remaining (h+1..19)!
# ------------------------------------------------------------------
print("\n=== 2. WITHIN-DAY DEPLETION / HAZARD: EARLY (09..13) -> REMAINING (14..19) ===")
targets_in = [("INVE", +1), ("INVE", -1), ("ENER", -1), ("ENER", +1), ("SUPP", -1), ("SUPP", +1), ("TRAD", +1), ("GEOP", +1)]
print("  [Self-depletion: P(rem>=1 | early>=1) vs P(rem>=1 | early==0) at cut=13:00 (bars 1..5 vs 6..11)]")
for cat, sg in targets_in:
    ps = []
    for tnm, T in [("PR", P), ("C4", C)]:
        arr = T["cube"][(cat, sg)]
        e = arr[:, 1:6].sum(axis=1) > 0
        rem = arr[:, 6:].sum(axis=1) > 0
        p1, p0 = rem[e].mean(), rem[~e].mean()
        r = np.corrcoef(e.astype(float), rem.astype(float))[0, 1]
        ps.append(f"{tnm}:p1={p1:.3f}({e.sum():3d}) vs p0={p0:.3f} (r={r:+.3f})")
    print(f"  {cat}{'+' if sg>0 else '-':1s}         | " + " | ".join(ps))

# Also check cross-topic depletion at cut=13:00 (e.g. early tot_intra, early INVE_int-, early ENER_int+, early opening INVE_pre)!
print("\n  [Cross-depletion: corr(antecedent at <=13:00, remaining 14..19 target) — BOTH tapes same sign & min|r|>=0.045]")
def early_feats(T):
    d = {}
    d["tot_in_09_13"] = T["tot_in_h"][:, 1:6].sum(axis=1).astype(float)
    d["tot_open"] = T["f"].filter(regex="_pre|_aft").sum(axis=1).to_numpy(float)
    d["r_08_13"] = T["br"][:, :6].sum(axis=1)
    d["abs_r_08_13"] = np.abs(d["r_08_13"])
    d["vol_08_13"] = T["vol"][:, :6].sum(axis=1)
    for k in ["INVE_pre-","INVE_pre+","INVE_aft+","ENER_pre+","ENER_pre-","SUPP_aft+","SUPP_aft-","PHYS_pre+","PHYS_pre-","TRAD_pre+","TRAD_pre-","GEOP_aft+","GEOP_aft-"]:
        d["op_"+k] = T["f"][k].to_numpy(float) if k in T["f"] else np.zeros(T["days"])
    for (cat, sg), arr in T["cube"].items():
        d[f"e_{cat}{'+' if sg>0 else '-'}"] = arr[:, 1:6].sum(axis=1).astype(float)
    # exact total of same category across 08:00..13:00
    for cat in ("INVE", "ENER", "SUPP"):
        d[f"e_tot_{cat}"] = d[f"e_{cat}+"] + d[f"e_{cat}-"]
    return d

EP, EC = early_feats(P), early_feats(C)
hits_in = []
for cat, sg in [("INVE", +1), ("INVE", -1), ("ENER", -1), ("SUPP", -1), ("TOT", 0)]:
    yp = (P["tot_in_h"][:, 6:].sum(1) if cat == "TOT" else P["cube"][(cat, sg)][:, 6:].sum(1)).astype(float)
    yc = (C["tot_in_h"][:, 6:].sum(1) if cat == "TOT" else C["cube"][(cat, sg)][:, 6:].sum(1)).astype(float)
    t_lbl = "rem_TOT_in" if cat == "TOT" else f"rem_{cat}{'+' if sg>0 else '-'}"
    for fk in EP:
        xp, xc = EP[fk], EC[fk]
        if xp.std() == 0 or xc.std() == 0: continue
        rp = np.corrcoef(xp, yp)[0, 1]; rc = np.corrcoef(xc, yc)[0, 1]
        if rp * rc > 0 and min(abs(rp), abs(rc)) >= 0.045:
            hits_in.append((min(abs(rp), abs(rc)), f"{fk} -> {t_lbl}", rp, rc))
for _, lbl, rp, rc in sorted(hits_in, reverse=True)[:30]:
    print(f"    {lbl:34s} | PR={rp:+.3f}  C4={rc:+.3f}")

# Check exact distribution of TOT_int per day (is it EXACTLY fixed or Poisson?)
print("\n  [Exact value counts of tot_intraday headlines/day (head/tail):]")
for tnm, T in [("PR", P), ("C4", C)]:
    vc = pd.Series(T["tot_in_h"].sum(1)).value_counts().sort_index()
    print(f"    {tnm}: " + " ".join(f"{int(k)}:{int(v)}" for k, v in vc.items()))
print("  [Exact value counts of tot_open (08:00 batch) headlines/day:]")
for tnm, T in [("PR", P), ("C4", C)]:
    vc = pd.Series(T["f"].filter(regex="_pre|_aft").sum(1)).value_counts().sort_index()
    print(f"    {tnm}: " + " ".join(f"{int(k)}:{int(v)}" for k, v in vc.items()))
# Check correlation between tot_open[d] and tot_intra[d], and between INVE_int[d] and INVE_pre[d]!
print("\n  [Exact SAME-DAY window quotas: open[d] vs intra[d] per category (corr):]")
for cat in ["INVE", "ENER", "SUPP", "PHYS", "TRAD", "GEOP", "ANAL", "MACR", "PROD"]:
    ps = []
    for tnm, T in [("PR", P), ("C4", C)]:
        op_c = T["f"].filter(regex=f"^{cat}_(pre|aft)").sum(1).to_numpy(float)
        in_c = T["f"].filter(regex=f"^{cat}_int").sum(1).to_numpy(float)
        r = np.corrcoef(op_c, in_c)[0, 1]
        ps.append(f"{tnm}:{r:+.3f}")
    print(f"    {cat}: " + " | ".join(ps))
# Check EXACT distribution of per-category count per window (e.g. INVE_pre, ENER_pre, SUPP_aft, INVE_int, ENER_int, SUPP_int)!
print("\n  [Fano factor (var/mean) of window TOTAL count per category:]")
for cat in ["INVE", "ENER", "SUPP", "PHYS", "TRAD", "GEOP"]:
    for w in ["aft", "pre", "int"]:
        ps = []
        for tnm, T in [("PR", P), ("C4", C)]:
            v = T["f"].filter(regex=f"^{cat}_{w}").sum(1).to_numpy(float)
            ps.append(f"{tnm}:mu={v.mean():.2f},F={v.var()/max(v.mean(),1e-9):.2f},max={int(v.max())}")
        print(f"    {cat}_{w}: " + " | ".join(ps))

# ------------------------------------------------------------------
# 3. DAY d (ALL NEWS + PRICE + VOL + WEEKDAY) -> DAY d+1 OPENING NEWS TARGETS!
# ------------------------------------------------------------------
print("\n=== 3. DAY d ANTECEDENTS -> DAY d+1 IMPORTANT OPENING LABELS (BOTH tapes same sign, min|r|>=0.048) ===")
def day_state(T):
    f = T["f"]
    d = {}
    for col in f.columns:
        d["d_" + col] = f[col].to_numpy(float)
    d["d_ret"] = T["ret_d"]
    d["d_abs_ret"] = np.abs(T["ret_d"])
    d["d_r08"] = T["br"][:, 0]
    d["d_r14_19"] = T["br"][:, 6:].sum(1)
    d["d_r19"] = T["br"][:, 11]
    d["d_vol"] = T["vol"].sum(1)
    d["d_vol_pm"] = T["vol"][:, 6:].sum(1)
    d["d_ret_5d"] = pd.Series(T["ret_d"]).rolling(5, min_periods=1).sum().to_numpy()
    d["d_tot_in"] = T["tot_in_h"].sum(1).astype(float)
    d["d_tot_op"] = f.filter(regex="_pre|_aft").sum(1).to_numpy(float)
    for i, dn in enumerate(["Mon","Tue","Wed","Thu","Fri"]):
        d[f"next_is_{dn}"] = np.r_[(T["wd"][1:] == i).astype(float), np.nan]
    return d

def day_targets(T):
    f = T["f"]
    g = lambda c: (f[c].to_numpy(float) > 0).astype(float) if c in f else np.zeros(T["days"])
    n_geop = np.sign(f.get("GEOP_pre+",0)-f.get("GEOP_pre-",0)+f.get("GEOP_aft+",0)-f.get("GEOP_aft-",0)).to_numpy(float)
    n_trad = np.sign(f.get("TRAD_pre+",0)-f.get("TRAD_pre-",0)+f.get("TRAD_aft+",0)-f.get("TRAD_aft-",0)).to_numpy(float)
    return {
        "next_INVE_pre-": g("INVE_pre-"),
        "next_INVE_pre+": g("INVE_pre+"),
        "next_INVE_pre_both": g("INVE_pre-") * g("INVE_pre+"),
        "next_INVE_pre_none": (1 - g("INVE_pre-")) * (1 - g("INVE_pre+")),
        "next_INVE_aft+": g("INVE_aft+"),
        "next_GT_dir": n_geop * n_trad,
        "next_GT_any": (n_geop * n_trad != 0).astype(float),
        "next_TRAD_pre-": g("TRAD_pre-"),
        "next_TRAD_pre+": g("TRAD_pre+"),
        "next_GEOP_aft+": g("GEOP_aft+"),
        "next_GEOP_aft-": g("GEOP_aft-"),
        "next_ENER_pre-": g("ENER_pre-"),
        "next_SUPP_aft-": g("SUPP_aft-"),
        "next_PHYS_aft-": g("PHYS_aft-"),
        "next_PHYS_pre-": g("PHYS_pre-"),
    }

SP, SC = day_state(P), day_state(C)
TP, TC = day_targets(P), day_targets(C)
hits_nd = []
for tn in TP:
    yp = TP[tn][1:]
    yc = TC[tn][1:]
    for fk in SP:
        xp = SP[fk][:-1]
        xc = SC[fk][:-1]
        mp = np.isfinite(xp) & np.isfinite(yp)
        mc = np.isfinite(xc) & np.isfinite(yc)
        if xp[mp].std() == 0 or xc[mc].std() == 0: continue
        rp = np.corrcoef(xp[mp], yp[mp])[0, 1]
        rc = np.corrcoef(xc[mc], yc[mc])[0, 1]
        if rp * rc > 0 and min(abs(rp), abs(rc)) >= 0.048:
            hits_nd.append((min(abs(rp), abs(rc)), f"{fk} -> {tn}", rp, rc))
for _, lbl, rp, rc in sorted(hits_nd, reverse=True)[:35]:
    print(f"  {lbl:38s} | PR={rp:+.3f}  C4={rc:+.3f}")

# ------------------------------------------------------------------
# 4. CHECK EXACT `d_ret` / `r_08_13` -> **ALL 9** NEXT-DAY `sent` (`pos` vs `neg`) & `intraday`!
#    (Remember C4 01_eda.py saw ANAL/PROD/MACRO had +0.04..+0.05 corr with past r12!)
# ------------------------------------------------------------------
print("\n=== 4. PRICE -> FUTURE HEADLINE SENTIMENT (REVERSE GRANGER, BOTH TAPES) ===")
for cat in sorted(P["n"]["category"].unique()):
    ps = []
    for tnm, T in [("PR", P), ("C4", C)]:
        n = T["n"]
        # Only bars with bi >= 12
        sub = n[(n.category == cat) & (n.bi >= 12)]
        bi = sub["bi"].values
        cl_f = T["cl"].ravel()
        op_f = T["op"].ravel()
        rp12 = (op_f[bi] / op_f[bi - 12] - 1.0) * 1e4
        rp3 = (op_f[bi] / op_f[bi - 3] - 1.0) * 1e4
        c12 = np.corrcoef(rp12, sub["sgn"].values)[0, 1]
        c3 = np.corrcoef(rp3, sub["sgn"].values)[0, 1]
        ps.append(f"{tnm}:r3={c3:+.3f},r12={c12:+.3f}")
    print(f"  {cat:18s} | " + " | ".join(ps))

# Also specifically check: DOES `r_08..13` predict `rem_INVE_int+` (14..19) & `next_INVE_pre` & `next_INVE_aft+`?!
print("\n=== 5. SPECIFIC CHECK: EARLY PRICE / EARLY NEWS -> `INVE_int+` (14..19) & PnL PRE-REACTION! ===")
for tnm, T in [("PR", P), ("C4", C)]:
    arr_p = T["cube"][("INVE", +1)]
    arr_m = T["cube"][("INVE", -1)]
    # Early cut at 13:00 (bars 1..5); check 14..19 (bars 6..11)
    rem_ip = arr_p[:, 6:].sum(1) > 0
    seen_ip = arr_p[:, 1:6].sum(1) > 0
    seen_im = arr_m[:, 1:6].sum(1) > 0
    r_early = T["br"][:, :6].sum(1)
    r_late = T["br"][:, 6:].sum(1)
    # Next day return
    r_next = np.r_[T["ret_d"][1:], np.nan]
    print(f"  [{tnm}]")
    print(f"    P(rem_INVE_int+ 14..19): base={rem_ip.mean():.3f} | seen_ip=1:{rem_ip[seen_ip].mean():.3f}({seen_ip.sum()}) vs 0:{rem_ip[~seen_ip].mean():.3f}")
    print(f"    corr(r_08_13, rem_ip)={np.corrcoef(r_early, rem_ip)[0,1]:+.3f} | r_14_19 | rem_ip=1:{r_late[rem_ip].mean():+.1f} vs 0:{r_late[~rem_ip].mean():+.1f}")
    print(f"    corr(r_08_13, next_ret)={np.corrcoef(r_early[:-1], r_next[:-1])[0,1]:+.3f} | r_next | seen_ip=1:{r_next[:-1][seen_ip[:-1]].mean():+.1f} vs 0:{r_next[:-1][~seen_ip[:-1]].mean():+.1f}")
    # Check **EXACT** `tot_in_09_13` -> `rem_INVE_int+` & `r_14_19` & `r_next`!
    e_cnt = T["tot_in_h"][:, 1:6].sum(1)
    print(f"    corr(tot_in_09_13, rem_ip)={np.corrcoef(e_cnt, rem_ip)[0,1]:+.3f}, corr(tot_in_09_13, r_14_19)={np.corrcoef(e_cnt, r_late)[0,1]:+.3f}, corr(tot_in_09_13, next_ret)={np.corrcoef(e_cnt[:-1], r_next[:-1])[0,1]:+.3f}")
    # Check **INVE_pre` -> `INVE_int+`!** (Does `INVE_pre-` or `INVE_pre+` or `Both` or `Neither` forecast same-day `INVE_int+`?!)
    ip0 = (T["f"]["INVE_pre+"] > 0).to_numpy()
    im0 = (T["f"]["INVE_pre-"] > 0).to_numpy()
    all_ip = arr_p[:, 1:].sum(1) > 0
    print(f"    P(same-day INVE_int+): neither={all_ip[~ip0&~im0].mean():.3f} | pos1={all_ip[ip0&~im0].mean():.3f} | neg1={all_ip[~ip0&im0].mean():.3f} | both={all_ip[ip0&im0].mean():.3f}")
    # Check `same-day INVE_pre` -> `next-day INVE_pre`!
    print(f"    corr(INVE_pre- [d], INVE_pre- [d+1])={np.corrcoef(im0[:-1], im0[1:])[0,1]:+.3f} | corr(INVE_pre+ [d], INVE_pre+ [d+1])={np.corrcoef(ip0[:-1], ip0[1:])[0,1]:+.3f}")

# Check **PRE-REACTION PnL**: test top replicating antecedents from Section 2 & 3!
print("\n=== 6. CHECK WHETHER ANY STRONGEST REPLICATING `d -> d+1` ANTECEDENT HAS REAL PnL (2.5bp/side, L0 & L1) ===")
# Check top 2-3 hits specifically inside the output above! Also test **exact** `seen_ip` (early 09..13 INVE_int+) -> short 14..19!
for nm, fn in [
    ("early_INVE_int+(09-13) -> -1 (14..19)", lambda T: (T["cube"][("INVE",+1)][:,1:6].sum(1)>0).astype(int)*-1),
    ("early_INVE_int+(09-11) -> -1 (12..19)", lambda T: (T["cube"][("INVE",+1)][:,1:4].sum(1)>0).astype(int)*-1),
    ("prev_day_tot_in high -> next day", lambda T: np.r_[0, np.where(T["tot_in_h"].sum(1)[:-1] >= 7, -1, np.where(T["tot_in_h"].sum(1)[:-1] <= 3, 1, 0))]),
]:
    ps = []
    for tnm, T in [("PR", P), ("C4", C)]:
        sig = fn(T)
        q = np.zeros((T["days"], 12))
        if "14..19" in nm:
            q[:, 6:] = sig[:, None]
        elif "12..19" in nm:
            q[:, 4:] = sig[:, None]
        else:
            q[:, :] = sig[:, None]
        qf = q.ravel()
        op_f, cl_f = T["op"].ravel(), T["cl"].ravel()
        for lag, ll in [(0, "L0"), (1, "L1")]:
            qs = np.roll(qf, lag)
            if lag: qs[:lag] = 0
            hr = qs*(cl_f/op_f-1) - np.abs(qs-np.r_[0,qs[:-1]])*2.5e-4
            sr = np.mean(hr)/np.std(hr,ddof=1)*ANN if np.std(hr,ddof=1)>0 else 0
            ps.append(f"{tnm}_{ll}={sr:+.2f}")
    print(f"  {nm:40s} | " + " ".join(ps))
