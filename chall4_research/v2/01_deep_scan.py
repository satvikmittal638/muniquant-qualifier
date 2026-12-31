"""Chall4 v2 Deep Detective Scan — strictly DEV-only (first 16,752 hourly bars / 1,396 days).
Searches systematically for what BOTH prior passes missed, especially in F7 & F8 (2025–2026-04-24).
Never touches final 2,040 bars.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

DATA = (Path(__file__).resolve().parents[2] / "practice_chall/muniquant_qualifier_history 4")
CUT = 16752
DAYS = CUT // 12  # 1396
BLOCK = 2040

h = pd.read_csv(DATA / "prices_hourly.csv", nrows=CUT, parse_dates=["timestamp", "bar_end"])
n_raw = pd.read_csv(DATA / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
n = n_raw[(n_raw["tradable_from_bar"] <= h["timestamp"].iloc[-1]) & (n_raw["timestamp"] <= h["bar_end"].iloc[-1])].copy()
del n_raw
n = n.sort_values(["tradable_from_bar", "timestamp", "news_id"]).reset_index(drop=True)

bmap = {ts: i for i, ts in enumerate(h["timestamp"])}
n["bi"] = n["tradable_from_bar"].map(bmap).astype(int)
n["di"] = n["bi"] // 12
n["hr_t"] = n["tradable_from_bar"].dt.hour
n["hr_p"] = n["timestamp"].dt.hour
n["min_p"] = n["timestamp"].dt.minute
n["sgn"] = np.where(n["sentiment"] == "positive", 1.0, -1.0)
n["wd"] = n["tradable_from_bar"].dt.dayofweek  # 0=Mon..4=Fri

fold_h = np.zeros(CUT, dtype=int)
fold_d = np.zeros(DAYS, dtype=int)
for f in range(8):
    s = CUT - (8 - f) * BLOCK
    fold_h[s : s + BLOCK] = f + 1
    fold_d[s // 12 : (s + BLOCK) // 12] = f + 1

h["di"] = np.arange(CUT) // 12
h["hr"] = h["timestamp"].dt.hour
h["wd"] = h["timestamp"].dt.dayofweek
h["dom"] = h["timestamp"].dt.day
h["month"] = h["timestamp"].dt.month
h["fold"] = fold_h
op = h["open"].astype(float).values
cl = h["close"].astype(float).values
vol = h["volume_lots"].astype(float).values
br = (cl / op - 1.0) * 1e4  # bar open->close bp

# Build exact inventory_chain target at day & hour level
days_ts = h["timestamp"].iloc[::12].reset_index(drop=True)
o = n[n["hr_t"] == 8]
def dflag(cat, win, sent):
    return days_ts.isin(o[(o.category==cat)&(o.window==win)&(o.sentiment==sent)]["tradable_from_bar"]).to_numpy(int)
def dnet(cat, wins):
    sub = o[(o.category==cat)&(o.window.isin(wins))]
    return sub.groupby("tradable_from_bar")["sgn"].sum().reindex(days_ts, fill_value=0.0).to_numpy()
stock = 2 * dflag("INVENTORIES", "pre_open", "negative") - 1
rev = dflag("INVENTORIES", "after_close", "positive")
dem = np.sign(dnet("PHYSICAL_DEMAND", ["pre_open", "after_close"]))
prev_inv_p = n[(n.window=="intraday")&(n.sentiment=="positive")&(n.category=="INVENTORIES")]
d_str = days_ts.dt.strftime("%Y-%m-%d")
warn = np.r_[0, d_str.isin(set(prev_inv_p["tradable_from_bar"].dt.strftime("%Y-%m-%d"))).to_numpy(int)[:-1]]
ic_raw = np.clip(stock + rev - dem, -2, 2)
ic_d = np.where(warn == 1, np.minimum(ic_raw, 0), ic_raw).astype(float)
ic_h = np.repeat(ic_d, 12)

ret_d = (cl[11::12] / op[::12] - 1.0) * 1e4
# Residualize daily return on inventory_chain (linear OLS on dev, for diagnostic only!)
beta_ic = np.cov(ret_d, ic_d)[0, 1] / np.var(ic_d)
resid_d = ret_d - beta_ic * ic_d
resid_h = br - (np.cov(br, ic_h)[0, 1] / np.var(ic_h)) * ic_h
print(f"DEV: {CUT} bars ({DAYS}d), F7 start={days_ts.iloc[fold_d==7].iloc[0].date()}, F8 start={days_ts.iloc[fold_d==8].iloc[0].date()}..{days_ts.iloc[-1].date()}")
print(f"ic_d beta={beta_ic:+.2f}bp/unit, corr(ret_d, ic_d)={np.corrcoef(ret_d, ic_d)[0,1]:+.3f}")

def show_stat(name, x, y, m1, m2, m_all=None):
    if m_all is None:
        m_all = np.ones(len(y), dtype=bool)
    ok = m_all & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 40 or np.std(x[ok]) < 1e-12:
        return None
    ca = np.corrcoef(x[ok], y[ok])[0, 1]
    t = ca * np.sqrt((ok.sum() - 2) / max(1 - ca**2, 1e-9))
    o1, o2 = m1 & ok, m2 & ok
    c1 = np.corrcoef(x[o1], y[o1])[0, 1] if (o1.sum()>20 and np.std(x[o1])>1e-12) else np.nan
    c2 = np.corrcoef(x[o2], y[o2])[0, 1] if (o2.sum()>20 and np.std(x[o2])>1e-12) else np.nan
    return (abs(t), name, ca, t, c1, c2)

F16_d, F78_d = (fold_d >= 1) & (fold_d <= 6), fold_d >= 7
F7_d, F8_d = fold_d == 7, fold_d == 8
F16_h, F78_h = (fold_h >= 1) & (fold_h <= 6), fold_h >= 7

# ---------------------------------------------------------------
# 1. PUBLICATION HOUR (hr_p) x CATEGORY -> DAY RET (for 08:00) & BAR H1/H6/H12 (for intraday)
# ---------------------------------------------------------------
print("\n=== 1. PUBLICATION HOUR (timestamp.hour) PROFILE IN 08:00 OPENING NEWS (bp, sgn*ret_d) ===")
for cat in ["ENERGY_COSTS", "SUPPLY_DISRUPTION", "INVENTORIES", "PHYSICAL_DEMAND", "TRADE_POLICY", "GEOPOLITICS", "MACRO", "PRODUCTION", "ANALYST_RESEARCH"]:
    sub = n[(n.hr_t == 8) & (n.category == cat)]
    parts = []
    for hr_lo, hr_hi, lbl in [(20, 21, "20-21"), (22, 23, "22-23"), (0, 3, "00-03"), (4, 5, "04-05"), (6, 7, "06-07")]:
        ss = sub[(sub.hr_p >= hr_lo) & (sub.hr_p <= hr_hi)]
        if len(ss) >= 25:
            v = ss["sgn"].values * ret_d[ss["di"].values]
            v2 = (ss["sgn"].values * ret_d[ss["di"].values])[F78_d[ss["di"].values]]
            p_pos = (ss["sgn"] > 0).mean() * 100
            parts.append(f"{lbl}:n={len(ss):4d},pos={p_pos:2.0f}%,all={v.mean():+5.1f},F78={v2.mean():+5.1f}")
    print(f"  {cat:17s} | " + " | ".join(parts))

# ---------------------------------------------------------------
# 2. INTRADAY PUBLICATION HOUR x CATEGORY -> FORWARD H6 & H12 (ALL vs F78)
# ---------------------------------------------------------------
print("\n=== 2. INTRADAY HOUR BUCKETS (09-11 vs 12-13 vs 14-16 vs 17-19) -> sgn*r12 (bp) ===")
def fwd_h(H):
    out = np.full(CUT, np.nan)
    out[:CUT - H] = (cl[H:] / op[1 : CUT - H + 1] - 1.0) * 1e4  # from open[t+1]
    return out
# From bar t open (tradable_from_bar = bi):
def fwd_open(bi, H):
    valid = bi + H - 1 < CUT
    out = np.full(len(bi), np.nan)
    out[valid] = (cl[bi[valid] + H - 1] / op[bi[valid]] - 1.0) * 1e4
    return out

intra_n = n[n["window"] == "intraday"].copy()
intra_n["r1"] = fwd_open(intra_n["bi"].values, 1)
intra_n["r6"] = fwd_open(intra_n["bi"].values, 6)
intra_n["r12"] = fwd_open(intra_n["bi"].values, 12)
intra_n["r24"] = fwd_open(intra_n["bi"].values, 24)
intra_n["res12"] = np.nan
for idx_row, (bi_v, sg_v) in enumerate(zip(intra_n["bi"].values, intra_n["sgn"].values)):
    pass
# Vectorized residual forward 12h sum
res_cs = np.r_[0.0, np.cumsum(resid_h)]
bi_i = intra_n["bi"].values
ok_i = bi_i + 12 <= CUT
r_res12 = np.full(len(intra_n), np.nan)
r_res12[ok_i] = res_cs[bi_i[ok_i] + 12] - res_cs[bi_i[ok_i]]
intra_n["res12"] = r_res12
intra_n["f78"] = F78_h[bi_i]

for cat in sorted(intra_n["category"].unique()):
    gc = intra_n[intra_n.category == cat]
    parts = []
    for hlo, hhi, lbl in [(9, 11, "09-11"), (12, 13, "12-13"), (14, 16, "14-16"), (17, 19, "17-19")]:
        ss = gc[(gc.hr_t >= hlo) & (gc.hr_t <= hhi)]
        v_a = (ss["sgn"] * ss["r12"]).dropna()
        v_2 = (ss.loc[ss.f78, "sgn"] * ss.loc[ss.f78, "r12"]).dropna()
        v_res = (ss["sgn"] * ss["res12"]).dropna()
        if len(v_a) >= 40:
            t_a = v_a.mean() / (v_a.std(ddof=1) / np.sqrt(len(v_a)))
            parts.append(f"{lbl}:all={v_a.mean():+5.1f}({t_a:+.1f}),r78={v_2.mean():+5.1f},res={v_res.mean():+5.1f}")
    print(f"  {cat:17s} | " + " | ".join(parts))

# ---------------------------------------------------------------
# 3. INTRADAY BIAS / RARE / STRENGTH CHECK BY EXACT SENTIMENT & CATEGORY
# ---------------------------------------------------------------
print("\n=== 3. ALL 18 INTRADAY (CAT, SENT) -> FORWARD [0,1],[0,6],[0,12],[0,24] & F78 ===")
for cat in sorted(intra_n["category"].unique()):
    for sg, sname in [(1, "+"), (-1, "-")]:
        ss = intra_n[(intra_n.category == cat) & (intra_n.sgn == sg)]
        r1 = ss["r1"].dropna(); r6 = ss["r6"].dropna(); r12 = ss["r12"].dropna(); r24 = ss["r24"].dropna()
        r12_2 = ss.loc[ss.f78, "r12"].dropna(); r24_2 = ss.loc[ss.f78, "r24"].dropna()
        t12 = r12.mean() / (r12.std(ddof=1)/np.sqrt(len(r12)))
        res12_m = ss["res12"].mean()
        if abs(t12) >= 1.7 or abs(r12_2.mean()) >= 15:
            print(f"  {cat:17s} {sname} n={len(ss):4d} | r1={r1.mean():+5.1f} r6={r6.mean():+5.1f} r12={r12.mean():+6.1f}({t12:+.1f}) r24={r24.mean():+6.1f} | res12={res12_m:+5.1f} | F78 r12={r12_2.mean():+5.1f} r24={r24_2.mean():+5.1f}")

# ---------------------------------------------------------------
# 4. CHECK timestamp MINUTE & STRENGTH (per category x window)!!
# ---------------------------------------------------------------
print("\n=== 4. STRENGTH & MINUTE CHECK PER (CAT, WIN) -> corr(strength, sgn*ret_d or sgn*r12) ===")
for cat in sorted(n["category"].unique()):
    for win in ["after_close", "pre_open", "intraday"]:
        ss = n[(n.category == cat) & (n.window == win)]
        if win != "intraday":
            y = ss["sgn"].values * ret_d[ss["di"].values]
        else:
            y = (ss["sgn"].values * fwd_open(ss["bi"].values, 12))
        ok = np.isfinite(y)
        cs = np.corrcoef(ss["strength"].values[ok], y[ok])[0, 1]
        cm = np.corrcoef(ss["min_p"].values[ok], y[ok])[0, 1]
        # also extreme strength: >0.8 vs <0.2
        cabs = np.corrcoef(ss["strength"].values[ok], np.abs(y[ok]))[0, 1]
        if abs(cs) > 0.06 or abs(cm) > 0.06 or abs(cabs) > 0.06:
            print(f"  {cat:17s} {win:11s} n={ok.sum():4d} | str->sr={cs:+.3f} str->|r|={cabs:+.3f} min->sr={cm:+.3f}")

# ---------------------------------------------------------------
# 5. FULL 9 x 3 x 5 (CAT x WIN x WEEKDAY) RESIDUAL SCAN (F1-6 vs F7-8!)
# ---------------------------------------------------------------
print("\n=== 5. TOP WEEKDAY x (CAT, WIN) CELLS ON RESIDUALIZED ret_d (checking BOTH F1-6 & F7-8!) ===")
# Build day-level (cat, win) signed sums
cw_cols = {}
for cat in sorted(n["category"].unique()):
    for win in ["after_close", "pre_open", "intraday"]:
        s = n[(n.category==cat)&(n.window==win)].groupby("di")["sgn"].sum().reindex(range(DAYS), fill_value=0.0).values
        cw_cols[(cat, win)] = s

hits_f78 = []
hits_f16 = []
wd_d = days_ts.dt.dayofweek.values
for (cat, win), x in cw_cols.items():
    # For intraday, shift by 1 day (strictly prior day!)
    xx = np.r_[0.0, x[:-1]] if win == "intraday" else x
    lbl = f"{cat[:4]}_{win[:2]}" + ("(d-1)" if win == "intraday" else "")
    for d_i, dnm in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"]):
        m1 = (wd_d == d_i) & F16_d
        m2 = (wd_d == d_i) & F78_d
        m7 = (wd_d == d_i) & F7_d
        m8 = (wd_d == d_i) & F8_d
        if np.std(xx[m1]) > 1e-9 and np.std(xx[m2]) > 1e-9:
            c1 = np.corrcoef(xx[m1], resid_d[m1])[0, 1]
            c2 = np.corrcoef(xx[m2], resid_d[m2])[0, 1]
            c7 = np.corrcoef(xx[m7], resid_d[m7])[0, 1] if np.std(xx[m7]) > 0 else np.nan
            c8 = np.corrcoef(xx[m8], resid_d[m8])[0, 1] if np.std(xx[m8]) > 0 else np.nan
            if abs(c2) >= 0.25 or (abs(c1) >= 0.14 and c1 * c2 > 0):
                hits_f78.append((abs(c2), f"{dnm} {lbl}", c1, c2, c7, c8))
            if abs(c1) >= 0.18:
                hits_f16.append((abs(c1), f"{dnm} {lbl}", c1, c2, c7, c8))

print("  [Consistent F1-6 & F7-8 OR strong F7-8 (|c2|>=0.25)]:")
for _, nm, c1, c2, c7, c8 in sorted(hits_f78, reverse=True)[:22]:
    print(f"    {nm:16s} | F16={c1:+.3f}  F78={c2:+.3f}  (F7={c7:+.2f}, F8={c8:+.2f})")
print("  [Strong F1-6 (|c1|>=0.18)]:")
for _, nm, c1, c2, c7, c8 in sorted(hits_f16, reverse=True)[:15]:
    print(f"    {nm:16s} | F16={c1:+.3f}  F78={c2:+.3f}  (F7={c7:+.2f}, F8={c8:+.2f})")

# ---------------------------------------------------------------
# 6. MULTI-DAY LAGS (k = 0..10 DAYS) OF EVERY (CAT, WIN) -> RESIDUALIZED ret_d!
# ---------------------------------------------------------------
print("\n=== 6. MULTI-DAY LAGS (d-k -> d, k=0..10) ON RESIDUALIZED ret_d (|c| >= 0.065) ===")
lag_hits = []
for (cat, win), x in cw_cols.items():
    k0 = 1 if win == "intraday" else 0
    for k in range(k0, 11):
        xx = np.r_[np.zeros(k), x[:-k]] if k > 0 else x
        ca = np.corrcoef(xx[k:], resid_d[k:])[0, 1]
        if abs(ca) >= 0.062:
            c1 = np.corrcoef(xx[F16_d], resid_d[F16_d])[0, 1]
            c2 = np.corrcoef(xx[F78_d], resid_d[F78_d])[0, 1]
            c7 = np.corrcoef(xx[F7_d], resid_d[F7_d])[0, 1]
            c8 = np.corrcoef(xx[F8_d], resid_d[F8_d])[0, 1]
            lag_hits.append((abs(ca), f"{cat[:4]}_{win[:2]}[d-{k}]", ca, c1, c2, c7, c8))
for _, nm, ca, c1, c2, c7, c8 in sorted(lag_hits, reverse=True)[:30]:
    print(f"  {nm:14s} | ALL={ca:+.3f}  F16={c1:+.3f}  F78={c2:+.3f}  (F7={c7:+.2f}, F8={c8:+.2f})")

# ---------------------------------------------------------------
# 7. RARE CATEGORY x CORE-3 & PAIRWISE CO-OCCURRENCE / SEQUENCES (d-1 -> d, and same-day 08:00)
# ---------------------------------------------------------------
print("\n=== 7. PAIRWISE NEWS SENTIMENT SEQUENCES -> RESIDUALIZED ret_d (checking BOTH F16 & F78!) ===")
# Check key counts/signs for all 9 categories at opening (ac+po) and prev intraday (d-1)
open_c = {cat: (cw_cols[(cat, "after_close")] + cw_cols[(cat, "pre_open")]) for cat in sorted(n["category"].unique())}
prev_in = {cat: np.r_[0.0, cw_cols[(cat, "intraday")][:-1]] for cat in sorted(n["category"].unique())}
prev_op = {cat: np.r_[0.0, open_c[cat][:-1]] for cat in sorted(n["category"].unique())}
# Test all (cat_A[d-1], cat_B[d]) products AND (cat_A[d_open], cat_B[d_open]) products!
pair_hits = []
cats = sorted(n["category"].unique())
for i, ca in enumerate(cats):
    for j, cb in enumerate(cats):
        if i < j:
            # same-day open product
            xa = open_c[ca]; xb = open_c[cb]
            xp = np.sign(xa) * np.sign(xb)
            st = show_stat(f"op({ca[:4]}*{cb[:4]})", xp, resid_d, F16_d, F78_d)
            if st and st[0] >= 2.2:
                pair_hits.append(st)
        # lag-1 prev_in[ca] * open[cb]
        xl = prev_in[ca] * open_c[cb]
        st2 = show_stat(f"in-1({ca[:4]})*op({cb[:4]})", xl, resid_d, F16_d, F78_d)
        if st2 and st2[0] >= 2.4:
            pair_hits.append(st2)
        # lag-1 prev_op[ca] * open[cb]
        xo = prev_op[ca] * open_c[cb]
        st3 = show_stat(f"op-1({ca[:4]})*op({cb[:4]})", xo, resid_d, F16_d, F78_d)
        if st3 and st3[0] >= 2.4:
            pair_hits.append(st3)
# Also test agreement with inventory_chain direction: rare_cat * sign(ic_d)
for cat in cats:
    for src, nm in [(open_c[cat], f"op({cat[:4]})"), (prev_in[cat], f"in-1({cat[:4]})"), (cw_cols[(cat,"pre_open")], f"po({cat[:4]})"), (cw_cols[(cat,"after_close")], f"ac({cat[:4]})")]:
        st = show_stat(f"{nm}*ic", src * np.sign(ic_d), resid_d, F16_d, F78_d)
        if st and st[0] >= 2.0:
            pair_hits.append(st)
for _, nm, ca, t, c1, c2 in sorted(pair_hits, reverse=True)[:25]:
    print(f"  {nm:26s} | ALL={ca:+.3f}(t={t:+.2f})  F16={c1:+.3f}  F78={c2:+.3f}")

# ---------------------------------------------------------------
# 8. HOUR-OF-DAY x PRICE/VOL/NEWS REGIME (check ALL 12 hours, F16 vs F78!)
# ---------------------------------------------------------------
print("\n=== 8. HOUR-OF-DAY CONTINUATION / REVERSAL MATRIX (r[h] -> r[h+1..19] & r[08..h] -> r[h+1..19], F16 vs F78) ===")
r_mat = br.reshape(DAYS, 12)
res_mat = resid_h.reshape(DAYS, 12)
for hi in range(11):
    # cumulative return 08..hi -> hi+1..19
    past_cum = r_mat[:, :hi+1].sum(axis=1)
    past_1 = r_mat[:, hi]
    fut_rem = r_mat[:, hi+1:].sum(axis=1)
    fut_next1 = r_mat[:, hi+1]
    c_c1 = np.corrcoef(past_cum[F16_d], fut_rem[F16_d])[0, 1]
    c_c2 = np.corrcoef(past_cum[F78_d], fut_rem[F78_d])[0, 1]
    c_n1 = np.corrcoef(past_1[F16_d], fut_next1[F16_d])[0, 1]
    c_n2 = np.corrcoef(past_1[F78_d], fut_next1[F78_d])[0, 1]
    # Also on residualized!
    rc_1 = np.corrcoef(res_mat[:, :hi+1].sum(axis=1)[F16_d], res_mat[:, hi+1:].sum(axis=1)[F16_d])[0, 1]
    rc_2 = np.corrcoef(res_mat[:, :hi+1].sum(axis=1)[F78_d], res_mat[:, hi+1:].sum(axis=1)[F78_d])[0, 1]
    print(f"  {hi+8:02d}->{hi+9:02d}..19 | cum->rem: {c_c1:+.2f}/{c_c2:+.2f} (res {rc_1:+.2f}/{rc_2:+.2f}) | 1h->next1h: {c_n1:+.2f}/{c_n2:+.2f}")

# ---------------------------------------------------------------
# 9. SESSION / CALENDAR / PREVIOUS-DAY / STREAK / VOLUME / VOLATILITY ON RESIDUAL!
# ---------------------------------------------------------------
print("\n=== 9. CALENDAR, STREAKS, PRICE, VOLUME, VOLATILITY ON RESIDUAL ret_d (F16 vs F78) ===")
vol_d = vol.reshape(DAYS, 12).sum(axis=1)
vol_prev = np.r_[np.nan, vol_d[:-1]]
r_prev = np.r_[np.nan, ret_d[:-1]]
r_prev2 = np.r_[np.nan, np.nan, ret_d[:-2]]
r_prev5 = pd.Series(ret_d).rolling(5).sum().shift(1).values
r_prev20 = pd.Series(ret_d).rolling(20).sum().shift(1).values
r_prev60 = pd.Series(ret_d).rolling(60).sum().shift(1).values
rv5 = pd.Series(ret_d).rolling(5).std().shift(1).values
rv20 = pd.Series(ret_d).rolling(20).std().shift(1).values
# intraday range proxy (abs(cl/op-1) sum of prev day, 100% live-safe!)
abs_h_sum = np.r_[np.nan, np.abs(br).reshape(DAYS, 12).sum(axis=1)[:-1]]
# trend consistency of prev day: ret_d / abs_h_sum
eff_prev = r_prev / np.where(abs_h_sum > 1e-6, abs_h_sum, np.nan)
# volume skew: afternoon(14-19) minus morning(08-13) of prev day
v_mat = vol.reshape(DAYS, 12)
v_am_pm_prev = np.r_[np.nan, (v_mat[:, 6:].sum(1) - v_mat[:, :6].sum(1))[:-1] / v_mat.sum(1)[:-1]]
# return morning vs afternoon of prev day
r_pm_prev = np.r_[np.nan, r_mat[:, 6:].sum(1)[:-1]]
r_am_prev = np.r_[np.nan, r_mat[:, :6].sum(1)[:-1]]
r_last1_prev = np.r_[np.nan, r_mat[:, 11][:-1]]
r_08_prev = np.r_[np.nan, r_mat[:, 0][:-1]]
# News-price divergence of prev day!
ic_prev = np.r_[0.0, ic_d[:-1]]
prev_div = ic_prev * (-r_prev)
prev_surprise = r_prev - beta_ic * ic_prev
# Weekday dummies, turn of month, Monday, Friday
is_mon = (wd_d == 0).astype(float)
is_fri = (wd_d == 4).astype(float)
dom_d = days_ts.dt.day.values
is_tom = ((dom_d <= 3) | (dom_d >= 28)).astype(float)
# Streaks of INVE_pre-
stk_inv = np.zeros(DAYS)
cur = 0
for i in range(DAYS):
    cur = (cur + 1) if stock[i] == 1 else (cur - 1 if cur <= 0 else -1)
    stk_inv[i] = cur
# Count of total news yesterday / today opening
tot_open_cnt = n[n.hr_t == 8].groupby("di").size().reindex(range(DAYS), fill_value=0).values.astype(float)
tot_in_prev = np.r_[0.0, n[n.window=="intraday"].groupby("di").size().reindex(range(DAYS), fill_value=0).values[:-1]]
# Non-core news count at opening
sec_open_cnt = n[(n.hr_t==8) & (~n.category.isin(["ENERGY_COSTS","SUPPLY_DISRUPTION","INVENTORIES"]))].groupby("di").size().reindex(range(DAYS), fill_value=0).values.astype(float)
# Price z-score vs 20d / 60d
c_d = cl[11::12]
c_prev = np.r_[np.nan, c_d[:-1]]
z20 = (c_prev - pd.Series(c_prev).rolling(20).mean().values) / pd.Series(c_prev).rolling(20).std().values
z60 = (c_prev - pd.Series(c_prev).rolling(60).mean().values) / pd.Series(c_prev).rolling(60).std().values

checks = [
    ("r_prev1", r_prev), ("r_prev2", r_prev2), ("r_prev5", r_prev5), ("r_prev20", r_prev20), ("r_prev60", r_prev60),
    ("r_am_prev", r_am_prev), ("r_pm_prev", r_pm_prev), ("r_08_prev", r_08_prev), ("r_last1_prev", r_last1_prev),
    ("rv5", rv5), ("rv20", rv20), ("abs_h_sum_prev", abs_h_sum), ("eff_prev", eff_prev),
    ("vol_prev", vol_prev), ("v_am_pm_prev", v_am_pm_prev),
    ("prev_div(ic*-r)", prev_div), ("prev_resid_r", prev_surprise),
    ("is_mon", is_mon), ("is_fri", is_fri), ("is_tom", is_tom),
    ("stk_inv_pre-", stk_inv), ("tot_open_cnt", tot_open_cnt), ("tot_in_prev", tot_in_prev), ("sec_open_cnt", sec_open_cnt),
    ("z20_px", z20), ("z60_px", z60),
    ("ic_prev", ic_prev), ("r_prev*ic_d", r_prev * ic_d), ("r_prev*sign(ic_d)", np.sign(r_prev) * np.sign(ic_d)),
]
for nm, x in checks:
    st = show_stat(nm, x, resid_d, F16_d, F78_d)
    if st and (abs(st[2]) >= 0.04 or abs(st[5]) >= 0.08):
        print(f"  {nm:20s} | ALL={st[2]:+.3f}(t={st[3]:+.2f})  F16={st[4]:+.3f}  F78={st[5]:+.3f}")

# ---------------------------------------------------------------
# 10. BAR-LEVEL: CHECK IF PREV-DAY / INTRADAY RARE NEWS DRIVES SPECIFIC **HOURS** OR **NEXT-DAY**!
# ---------------------------------------------------------------
print("\n=== 10. NEWS-PRICE CONDITIONING: EXACT SIGN OF INTRADAY NEWS vs BAR RETURN & VOLUME ===")
# For ALL 3 core intraday rare events, check F1-6 vs F7-8 separately!
for cat, sg, lbl in [("ENERGY_COSTS",-1,"int_ENE-"), ("SUPPLY_DISRUPTION",-1,"int_SUP-"), ("INVENTORIES",1,"int_INV+"),
                     ("ENERGY_COSTS",1,"int_ENE+"), ("SUPPLY_DISRUPTION",1,"int_SUP+"), ("INVENTORIES",-1,"int_INV-")]:
    ss = intra_n[(intra_n.category==cat)&(intra_n.sgn==sg)]
    for pnm, pm in [("F16", ~ss.f78), ("F78", ss.f78)]:
        sub = ss[pm]
        b_i = sub["bi"].values
        valid = b_i + 12 < CUT
        b_i = b_i[valid]
        r_m3 = (op[b_i] / op[np.maximum(b_i-3,0)] - 1) * 1e4
        r_01 = (cl[b_i] / op[b_i] - 1) * 1e4
        r_13 = (cl[b_i+2] / cl[b_i] - 1) * 1e4
        r_36 = (cl[b_i+5] / cl[b_i+2] - 1) * 1e4
        r_612 = (cl[b_i+11] / cl[b_i+5] - 1) * 1e4
        r_tot = (cl[b_i+11] / op[b_i] - 1) * 1e4
        print(f"  {lbl} {pnm} n={len(b_i):4d} | prev3={r_m3.mean():+5.1f} -> [0,1]={r_01.mean():+5.1f} [1,3]={r_13.mean():+5.1f} [3,6]={r_36.mean():+5.1f} [6,12]={r_612.mean():+5.1f} | tot12={r_tot.mean():+6.1f}")
        # Check if same-day morning or volume changes it
        
# Check if prev_intra_INV+ is stronger in ANY hour of day d-1!
print("\n=== 11. PREV-DAY INTRADAY INVENTORIES+ & ENE- & SUP- BY ARRIVAL HOUR -> NEXT DAY RET (bp) ===")
for cat, sg, lbl in [("INVENTORIES",1,"INV+"), ("ENERGY_COSTS",-1,"ENE-"), ("SUPPLY_DISRUPTION",-1,"SUP-")]:
    parts = []
    for hlo, hhi, hlbl in [(9,11,"09-11"), (12,14,"12-14"), (15,17,"15-17"), (18,19,"18-19")]:
        ss = n[(n.window=="intraday")&(n.category==cat)&(n.sgn==sg)&(n.hr_t>=hlo)&(n.hr_t<=hhi)]
        d_next = ss["di"].values + 1
        ok = d_next < DAYS
        d_next = d_next[ok]
        y_all = ret_d[d_next]
        y_78 = y_all[F78_d[d_next]]
        parts.append(f"{hlbl}:n={len(d_next):3d},all={y_all.mean():+5.1f},F78={y_78.mean():+5.1f}")
    print(f"  {lbl:5s} -> d+1 | " + " | ".join(parts))

# Check if raw volume on day d-1 / opening hour 08:00 / specific hour predicts return!
print("\n=== 12. EXACT HOURLY NEWS COUNT / VOLUME / DISCREPANCY -> RESIDUALIZED NEXT BAR ===")
n_cnt_h = n.groupby("bi").size().reindex(range(CUT), fill_value=0).values.astype(float)
for nm, x in [
    ("vol_h", vol),
    ("vol_h_chg", np.r_[0.0, np.diff(vol)]),
    ("n_cnt_h", n_cnt_h),
    ("abs_br", np.abs(br)),
    ("br_lag0", br),
]:
    st1 = show_stat(nm+"->res_h+1", x[:-1], resid_h[1:], F16_h[1:], F78_h[1:])
    if st1:
        print(f"  {nm:12s}->res_h+1 | ALL={st1[2]:+.3f}(t={st1[3]:+.2f})  F16={st1[4]:+.3f}  F78={st1[5]:+.3f}")
PY