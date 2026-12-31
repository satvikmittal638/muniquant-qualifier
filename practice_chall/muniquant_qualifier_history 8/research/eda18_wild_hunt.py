import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

BASE = Path(__file__).resolve().parent.parent
h = pd.read_csv(BASE / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).sort_values("timestamp").reset_index(drop=True)
n = pd.read_csv(BASE / "news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)

h["ret"] = h["close"] / h["open"] - 1.0
h["hour"] = h["timestamp"].dt.hour
h["date"] = h["timestamp"].dt.date
h["year"] = h["timestamp"].dt.year
h["bar_idx"] = np.arange(len(h))
ts_to_idx = dict(zip(h["timestamp"], h["bar_idx"]))
n["t_idx"] = n["tradable_from_bar"].map(ts_to_idx)
n_in = n.dropna(subset=["t_idx"]).copy()
n_in["t_idx"] = n_in["t_idx"].astype(int)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)
n_in["val"] = n_in["sgn"] * n_in["strength"]

d_idx = np.where(h["hour"].values == 8)[0]
n_days = len(d_idx)
dates = h.loc[d_idx, "date"].values
years = h.loc[d_idx, "year"].values
dows = pd.to_datetime(dates).dayofweek.values
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)

opens = h["open"].values
closes = h["close"].values
rday = closes[d_idx + 11] / opens[d_idx] - 1.0
def get_ind(cat, win, sent):
    sw = n_in[(n_in.category == cat) & (n_in.window == win) & (n_in.sentiment == sent)]
    return (sw.groupby("d").size().reindex(range(n_days), fill_value=0).values >= 1).astype(int)
I_ind = get_ind("INVENTORIES", "pre_open", "negative")
M_ind = get_ind("MACRO", "pre_open", "negative")
P_ind = get_ind("PRODUCTION", "after_close", "positive")
bm = ((years <= 2024) & (dows == 0) & (M_ind == 0)).astype(int)
bw = ((years <= 2024) & (dows == 2) & (P_ind == 0)).astype(int)
bf = ((years <= 2024) & (dows == 4) & (I_ind == 0)).astype(int)
g21 = (years >= 2021) & (years <= 2024)
g25 = years >= 2025
Xb = np.column_stack([np.ones(g21.sum()), bm[g21], bw[g21], bf[g21]])
res_d = rday.copy()
res_d[g21] = rday[g21] - Xb @ np.linalg.lstsq(Xb, rday[g21], rcond=None)[0]

print("=== 1. DEEP CHECK OF `ENERGY_COSTS` `pre_open` ON FRIDAY: SUM vs FIRST vs LAST vs MAX-STR vs CONTRADICTION ===")
ep = n_in[(n_in.category=="ENERGY_COSTS") & (n_in.window=="pre_open")].sort_values("timestamp")
ep_sum = ep.groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).values
ep_first = ep.groupby("d")["sgn"].first().reindex(range(n_days), fill_value=0).values
ep_last = ep.groupby("d")["sgn"].last().reindex(range(n_days), fill_value=0).values
ep_max = ep.loc[ep.groupby("d")["strength"].idxmax()].set_index("d")["sgn"].reindex(range(n_days), fill_value=0).values
ep_val = ep.groupby("d")["val"].sum().reindex(range(n_days), fill_value=0).values
ep_cnt = ep.groupby("d").size().reindex(range(n_days), fill_value=0).values
# Also check `after_close` ENE + `pre_open` ENE!
ea = n_in[(n_in.category=="ENERGY_COSTS") & (n_in.window=="after_close")]
ea_sum = ea.groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).values

for nm, arr in [("sum_sgn", ep_sum), ("first_sgn", ep_first), ("last_sgn", ep_last), ("maxstr_sgn", ep_max), ("sum_val", ep_val), ("aft+pre_sum", ep_sum+ea_sum)]:
    parts = []
    for lbl, m in [("21-24", g21&(dows==4)), ("25-26", g25&(dows==4)), ("ALL", (years>=2021)&(dows==4))]:
        nz = m & (arr != 0)
        tr = -np.sign(arr[nz]) * res_d[nz] * 1e4
        r_c = np.corrcoef(-arr[m], res_d[m])[0, 1]
        parts.append(f"{lbl}:r={r_c:+.3f} n={nz.sum():3d} g={tr.mean():+5.1f} t={tr.mean()/tr.std()*np.sqrt(len(tr)):+4.2f}")
    print(f"  {nm:12s} | " + " | ".join(parts))

# Check when ep_first != ep_last (1 pos and 1 neg on Friday!):
conf = (years>=2021) & (dows==4) & (ep_first != 0) & (ep_last != 0) & (ep_first != ep_last)
print(f"\n  Contradictory FRI ENE_pre (n={conf.sum()}): -first={(-ep_first[conf]*res_d[conf]*1e4).mean():+.1f} bps, -last={(-ep_last[conf]*res_d[conf]*1e4).mean():+.1f} bps, -maxstr={(-ep_max[conf]*res_d[conf]*1e4).mean():+.1f} bps")

# Check FRI ENE_pre_s holding period: 08..19 vs 09..19 vs 10..19 vs 10..17!
print("\n  FRI ENE_pre_s holding windows (ALL 21-26, resid):")
R_mat = h["ret"].values.reshape(-1, 12)
R_res = R_mat.copy()
R_res[g21] = R_mat[g21] - Xb @ np.linalg.lstsq(Xb, R_mat[g21], rcond=None)[0]
for a, b in [(0,12), (1,12), (2,12), (2,10), (0,6), (6,12)]:
    nz = (years>=2021) & (dows==4) & (ep_sum != 0)
    y = R_res[nz, a:b].sum(axis=1) * 1e4
    tr = -np.sign(ep_sum[nz]) * y
    tr25 = -np.sign(ep_sum[nz & g25]) * R_res[nz & g25, a:b].sum(axis=1) * 1e4
    print(f"    {8+a:02d}:00->{8+b:02d}:00: ALL g={tr.mean():+5.1f} sd={tr.std():5.1f} sr={tr.mean()/tr.std():+.3f} t={tr.mean()/tr.std()*np.sqrt(len(tr)):+.2f} | 25-26 g={tr25.mean():+5.1f} sr={tr25.mean()/tr25.std():+.3f}")

print("\n=== 2. CHECK *LAGGED* 2..5 DAY EFFECTS OF ALL 9 CATEGORIES (d-k -> d!) ===")
cats = sorted(n_in["category"].unique())
hits = []
for c in cats:
    for w in ["after_close","pre_open","intraday"]:
        sw = n_in[(n_in.category==c)&(n_in.window==w)]
        s = sw.groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).values
        for lag in [1, 2, 3, 4, 5]:
            s_l = np.r_[np.zeros(lag), s[:-lag]]
            r1 = np.corrcoef(s_l[g21], res_d[g21])[0,1]; t1 = r1*np.sqrt(g21.sum())
            r2 = np.corrcoef(s_l[g25], res_d[g25])[0,1]; t2 = r2*np.sqrt(g25.sum())
            if r1*r2 > 0 and abs(t1) > 1.7 and abs(t2) > 1.7:
                hits.append((abs(t1)+abs(t2), c, w, lag, r1, t1, r2, t2))
print(f"  Consistent lagged news (k=1..5d, |t1|>1.7 & |t2|>1.7): {len(hits)}")
for _, c, w, lag, r1, t1, r2, t2 in sorted(hits, reverse=True)[:15]:
    print(f"    {c:17s} {w:11s} L{lag}d: 21-24={r1:+.3f}({t1:+.2f})  25-26={r2:+.3f}({t2:+.2f})")

print("\n=== 3. CHECK *THU* `> +300 bps` DAYS IN 2021-24 (ANY HIDDEN 4TH BOMB?!) ===")
thu_big = np.where(g21 & (dows == 3) & (rday > 0.03))[0]
for i in thu_big:
    day_n = n_in[n_in["d"] == i]
    pre_str = [(c[:3], int((day_n[(day_n.category==c)&(day_n.window=="pre_open")]["sgn"]).sum()), int((day_n[(day_n.category==c)&(day_n.window=="after_close")]["sgn"]).sum())) for c in ["INVENTORIES","MACRO","PRODUCTION","ENERGY_COSTS"]]
    print(f"  {dates[i]} rday={rday[i]*1e4:+6.0f} r_d1={rday[i-1]*1e4:+6.0f} r_d2={rday[i-2]*1e4:+6.0f} pre/aft={pre_str}")

print("\n=== 4. CHECK *NEWS* `cnt==1` (SOLO) & `EXTREME STRENGTH` (>0.80) IN BOTH ERAS (HOURLY & DAILY) ===")
for c in cats:
    for lbl_s, cond in [("str>0.80", n_in.strength > 0.80), ("str<0.20", n_in.strength < 0.20)]:
        sub = n_in[(n_in.category==c) & cond]
        idx = sub["t_idx"].values; sgn = sub["sgn"].values
        ok = idx + 11 < len(h)
        r1 = (closes[idx[ok]] / opens[idx[ok]] - 1) * sgn[ok] * 1e4
        r12 = (closes[idx[ok]+11] / opens[idx[ok]] - 1) * sgn[ok] * 1e4
        yr = h["year"].values[idx[ok]]
        m1, m2 = (yr>=2021)&(yr<=2024), yr>=2025
        t1_12 = r12[m1].mean()/(r12[m1].std()+1e-9)*np.sqrt(m1.sum())
        t2_12 = r12[m2].mean()/(r12[m2].std()+1e-9)*np.sqrt(m2.sum())
        if t1_12 * t2_12 > 0 and abs(t1_12) > 1.8 and abs(t2_12) > 1.8:
            print(f"  {c:17s} {lbl_s}: f12 21-24={r12[m1].mean():+5.1f}({t1_12:+.1f}) 25-26={r12[m2].mean():+5.1f}({t2_12:+.1f})")

print("\n=== 5. CHECK `vol_adj` / `spr_adj` EXTREMES (HOURLY, NEWS-ADJUSTED) ===")
bar_cnt = n_in.groupby("t_idx").size().reindex(range(len(h)), fill_value=0).values
h["has_news"] = (bar_cnt > 0).astype(int)
h["vol_adj"] = h["volume_lots"] / h.groupby(["hour","has_news"])["volume_lots"].transform("mean")
h["spr_adj"] = h["avg_spread_usd"] / h.groupby(["hour","has_news"])["avg_spread_usd"].transform("mean")
nr1 = h["ret"].shift(-1).values * 1e4
nr12 = (h["close"].shift(-12) / h["open"].shift(-1) - 1).values * 1e4
for lbl, cond in [("vol_adj>2.0", h.vol_adj>2.0), ("vol_adj<0.5", h.vol_adj<0.5), ("spr_adj>1.5", h.spr_adj>1.5),
                  ("vol_adj>1.5 & r>0", (h.vol_adj>1.5)&(h.ret>0)), ("vol_adj>1.5 & r<0", (h.vol_adj>1.5)&(h.ret<0))]:
    for elbl, em in [("21-24", h.year.between(2021,2024).values), ("25-26", (h.year>=2025).values)]:
        ok = cond.values & em & np.isfinite(nr12)
        if ok.sum() > 20:
            print(f"  {lbl:18s} {elbl}: n={ok.sum():4d} f1={nr1[ok].mean():+5.1f} f12={nr12[ok].mean():+5.1f} (t12={nr12[ok].mean()/nr12[ok].std()*np.sqrt(ok.sum()):+.2f})")

print("\n=== 6. CHECK `THU` `ENE_pre_s` (REMEMBER ALL: +19.6 bps, t=+1.77!) BY HALF-YEAR ===")
h_ys = pd.Series(years).astype(str) + np.where(pd.to_datetime(dates).month <= 6, "H1", "H2")
for hy in sorted(h_ys[years >= 2021].unique()):
    m = (h_ys.values == hy) & (dows == 3) & (ep_sum != 0)
    tr = -np.sign(ep_sum[m]) * res_d[m] * 1e4
    print(f"  {hy} THU ENE_pre_s: n={m.sum():2d} g={tr.mean():+6.1f} hit={(tr>0).mean():.2f}")

print("\n=== 7. CHECK `NEWS INTER-ARRIVAL TIME` & `HEADLINE COUNT BURSTS` ===")
n_all = n.sort_values("timestamp").copy()
n_all["gap_min"] = n_all["timestamp"].diff().dt.total_seconds() / 60.0
n_in["gap_min"] = n_all.loc[n_in.index, "gap_min"]
n_in["same_cat_gap_hr"] = n_in.sort_values("timestamp").groupby("category")["timestamp"].diff().dt.total_seconds() / 3600.0
for lbl, m in [("21-24", (n_in.timestamp.dt.year>=2021)&(n_in.timestamp.dt.year<=2024)), ("25-26", n_in.timestamp.dt.year>=2025)]:
    sub = n_in[m & n_in.gap_min.notna()]
    r0 = h["ret"].values[sub["t_idx"].values]
    print(f"  {lbl}: corr(gap_min, sgn*r0)={np.corrcoef(sub.gap_min, sub.sgn*r0)[0,1]:+.4f} corr(gap_min, |r0|)={np.corrcoef(sub.gap_min, np.abs(r0))[0,1]:+.4f}")

print("\n=== 8. CHECK `r_d2` + `r_d1` INTERACTION & `r_d2` `08..19` vs `09..19` vs `08..17` ===")
rp2 = np.r_[np.nan, np.nan, rday[:-2]]
rp1 = np.r_[np.nan, rday[:-1]]
for lbl, m in [("21-24", g21), ("25-26", g25), ("ALL", years >= 2021)]:
    ok = m & np.isfinite(rp2) & np.isfinite(rp1)
    agree = ok & (np.sign(rp2) == np.sign(rp1))
    opp = ok & (np.sign(rp2) != np.sign(rp1))
    ta = -np.sign(rp2[agree]) * res_d[agree] * 1e4
    to = -np.sign(rp2[opp]) * res_d[opp] * 1e4
    print(f"  {lbl:6s} r_d2 trade: agree(rp1==rp2) n={agree.sum():3d} g={ta.mean():+5.1f} t={ta.mean()/ta.std()*np.sqrt(len(ta)):+4.2f} | opp(rp1!=rp2) n={opp.sum():3d} g={to.mean():+5.1f} t={to.mean()/to.std()*np.sqrt(len(to)):+4.2f}")

print("\n=== 9. CHECK `r_d2` HOLDING WINDOW & `FRI` + `r_d2` COMBINED OVERLAP ===")
# Does FRI ENE_pre_s interact with r_d2?
mf = (years >= 2021) & (dows == 4) & (ep_sum != 0) & np.isfinite(rp2)
ag_f = mf & (-np.sign(ep_sum) == -np.sign(rp2))
op_f = mf & (-np.sign(ep_sum) != -np.sign(rp2))
print(f"  FRI ENE_pre_s agrees w/ r_d2 (n={ag_f.sum()}): FRI_dir ret={(-np.sign(ep_sum[ag_f])*res_d[ag_f]*1e4).mean():+.1f} bps (25-26: {(-np.sign(ep_sum[ag_f&g25])*res_d[ag_f&g25]*1e4).mean():+.1f})")
print(f"  FRI ENE_pre_s opposes r_d2   (n={op_f.sum()}): FRI_dir ret={(-np.sign(ep_sum[op_f])*res_d[op_f]*1e4).mean():+.1f} bps (25-26: {(-np.sign(ep_sum[op_f&g25])*res_d[op_f&g25]*1e4).mean():+.1f})")
