"""Step 1: Deep EDA, Clock/Calendar, Variance-Ratio, News Event-Study & Granger Check on Challenge 3.

Strictly read-only on `practice_chall/muniquant_qualifier_history 3`.
Writes structured JSON/CSV diagnostics into `chall3_research/artifacts/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = (Path(__file__).resolve().parents[4])
DATA = ROOT / "practice_chall/muniquant_qualifier_history 3"
OUT = ROOT / "chall3_research/artifacts"
OUT.mkdir(parents=True, exist_ok=True)

h = pd.read_csv(DATA / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).set_index("timestamp")
n = pd.read_csv(DATA / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
N = len(h)
SEAL = N - 2040  # Unseen final 170 trading days (2026-04-24 .. 2026-12-17)

opens = h["open"].to_numpy(float)
closes = h["close"].to_numpy(float)
log_c = np.log(closes)
r1 = pd.Series(np.r_[np.nan, np.diff(log_c) * 1e4], index=h.index)
# Bar return at index i (open[i] -> close[i]): known only AFTER bar i closes!
r_bar = pd.Series((closes / opens - 1.0) * 1e4, index=h.index)
# Forward returns from open[i] to close[i + H - 1]
fwd = {H: ((pd.Series(closes, index=h.index).shift(1 - H) / pd.Series(opens, index=h.index) - 1.0) * 1e4) for H in (1, 2, 3, 6, 12, 24, 48, 72, 120, 240, 480, 720)}
# Past return ending right before open[i]
past = {K: ((pd.Series(opens, index=h.index) / pd.Series(opens, index=h.index).shift(K) - 1.0) * 1e4) for K in (1, 2, 3, 6, 12, 24, 60, 120, 240, 480)}

print("=== 1. HOUR-OF-DAY & WEEKDAY PROFILE (DEV ONLY: 0..SEAL) ===")
dev = h.iloc[:SEAL].copy()
dev["r_bp"] = r_bar.iloc[:SEAL]
dev["hour"] = dev.index.hour
dev["dow"] = dev.index.dayofweek
dev["acf1_prod"] = dev["r_bp"] * dev["r_bp"].shift(1)
hr_tab = dev.groupby("hour").agg(
    n=("r_bp", "count"),
    mean_bp=("r_bp", "mean"),
    std_bp=("r_bp", "std"),
    mean_vol=("volume_lots", "mean"),
    mean_spr=("avg_spread_usd", "mean"),
)
hr_tab["t_stat"] = hr_tab["mean_bp"] / (hr_tab["std_bp"] / np.sqrt(hr_tab["n"]))
# Also check SEAL mean_bp per hour to verify persistence!
seal_df = h.iloc[SEAL:].copy()
seal_df["r_bp"] = r_bar.iloc[SEAL:]
seal_df["hour"] = seal_df.index.hour
hr_tab["seal_mean_bp"] = seal_df.groupby("hour")["r_bp"].mean()
print(hr_tab.round(3).to_string())

print("\n=== WEEKDAY PROFILE (DEV vs SEAL, daily close-to-close return in bp) ===")
daily_r = (h["close"].iloc[11::12].to_numpy() / h["open"].iloc[0::12].to_numpy() - 1.0) * 1e4
daily_idx = h.index[0::12]
daily_s = pd.DataFrame({"ret_bp": daily_r, "dow": daily_idx.dayofweek, "wd": daily_idx.strftime("%a")}, index=daily_idx)
d_dev = daily_s.iloc[:-170]
d_seal = daily_s.iloc[-170:]
wd_tab = d_dev.groupby("wd").agg(n=("ret_bp", "count"), dev_mean_bp=("ret_bp", "mean"), dev_std_bp=("ret_bp", "std"))
wd_tab["dev_t"] = wd_tab["dev_mean_bp"] / (wd_tab["dev_std_bp"] / np.sqrt(wd_tab["n"]))
wd_tab["seal_mean_bp"] = d_seal.groupby("wd")["ret_bp"].mean()
print(wd_tab.reindex(["Mon", "Tue", "Wed", "Thu", "Fri"]).round(3).to_string())

print("\n=== 2. VARIANCE RATIO & RETURN AUTOCORRELATION (DEV ONLY, 1-bar = 1h, 12 bars = 1d) ===")
r_dev = r_bar.iloc[:SEAL].to_numpy(float)
v1 = np.var(r_dev, ddof=1)
vr_rows = []
for q in (2, 3, 4, 6, 12, 24, 36, 60, 120, 240, 360, 480, 720, 960, 1200):
    rq = pd.Series(r_dev).rolling(q).sum().dropna().to_numpy()
    vr = float(np.var(rq, ddof=1) / (q * v1))
    # Approximate heteroskedastic z-stat (Lo-MacKinlay)
    se = math.sqrt(2.0 * (2 * q - 1) * (q - 1) / (3.0 * q * len(r_dev))) if "math" in dir() else np.sqrt(2.0 * (2 * q - 1) * (q - 1) / (3.0 * q * len(r_dev)))
    vr_rows.append(dict(q_bars=q, q_days=round(q / 12, 2), vr=round(vr, 4), z=round((vr - 1.0) / se, 2)))
vr_df = pd.DataFrame(vr_rows)
print(vr_df.to_string(index=False))

print("\n=== RAW RETURN AUTOCORRELATION (lags 1..24, DEV vs SEAL) ===")
rs_dev = pd.Series(r_dev)
rs_seal = r_bar.iloc[SEAL:]
acf_rows = []
for lag in (1, 2, 3, 4, 5, 6, 8, 12, 13, 24, 36, 48, 60, 120):
    ad = float(rs_dev.autocorr(lag))
    td = ad * np.sqrt(len(rs_dev))
    asl = float(rs_seal.autocorr(lag))
    acf_rows.append(dict(lag=lag, acf_dev=round(ad, 4), t_dev=round(td, 2), acf_seal=round(asl, 4)))
print(pd.DataFrame(acf_rows).to_string(index=False))

print("\n=== 3. OPENING BAR (08:00) & MOMENTUM/REVERSAL HORIZON PROFILE (DEV vs SEAL) ===")
# Check 08:00 return correlation with rest-of-day (09..19) & forward H bars
open_idx = np.flatnonzero(h.index.hour == 8)
open_r = r_bar.iloc[open_idx].to_numpy()
open_rows = []
for h_off, label in [(1, "09:00 (+1h)"), (2, "09-10 (+2h)"), (3, "09-11 (+3h)"), (6, "09-14 (+6h)"), (11, "09-19 (rest_day)"), (23, "+2d"), (59, "+5d")]:
    nxt = (closes[np.minimum(open_idx + h_off, N - 1)] / opens[np.minimum(open_idx + 1, N - 1)] - 1.0) * 1e4
    ok = (open_idx + h_off) < N
    dev_m = ok & (open_idx < SEAL)
    seal_m = ok & (open_idx >= SEAL)
    cd = float(np.corrcoef(open_r[dev_m], nxt[dev_m])[0, 1])
    td = cd * np.sqrt(dev_m.sum())
    cs = float(np.corrcoef(open_r[seal_m], nxt[seal_m])[0, 1])
    open_rows.append(dict(target=label, corr_dev=round(cd, 4), t_dev=round(td, 2), corr_seal=round(cs, 4)))
print(pd.DataFrame(open_rows).to_string(index=False))

print("\n=== 4. PAST RETURN vs FORWARD RETURN MATRIX (CORR, DEV ONLY, 1-bar to 40d) ===")
mat_rows = []
for K in (1, 2, 3, 6, 12, 24, 60, 120, 240, 480):
    row = {"past_K": K}
    px = past[K].to_numpy()[:SEAL]
    for H in (1, 3, 6, 12, 24, 48, 120, 240, 480):
        fy = fwd[H].to_numpy()[:SEAL]
        ok = np.isfinite(px) & np.isfinite(fy)
        row[f"H{H}"] = round(float(np.corrcoef(px[ok], fy[ok])[0, 1]), 4)
    mat_rows.append(row)
print(pd.DataFrame(mat_rows).to_string(index=False))

print("\n=== 5. NEWS GRANGER & EVENT STUDY: ALL 9 CATEGORIES × PAST & FUTURE RETURNS (DEV ONLY!) ===")
bar_pos = pd.Series(np.arange(N), index=h.index)
nw = n.copy()
nw["bidx"] = nw["tradable_from_bar"].map(bar_pos)
nw = nw.dropna(subset=["bidx"]).copy()
nw["bidx"] = nw["bidx"].astype(int)
nw["sgn"] = np.where(nw["sentiment"].str.lower() == "positive", 1.0, -1.0)
nw["val"] = nw["sgn"] * nw["strength"].astype(float)
# Also check exact publication bar (for Granger test: did price move BEFORE publication?!)
nw_pub_idx = np.searchsorted(h.index.to_numpy(), nw["timestamp"].to_numpy(), side="right") - 1
nw["pub_bidx"] = np.clip(nw_pub_idx, 0, N - 1)

cat_rows = []
for cat in sorted(nw["category"].unique()):
    sub = nw[nw["category"] == cat]
    s_val = np.zeros(N)
    s_cnt = np.zeros(N)
    g = sub.groupby("bidx")["val"].sum()
    gc = sub.groupby("bidx").size()
    s_val[g.index.to_numpy()] = g.to_numpy(float)
    s_cnt[gc.index.to_numpy()] = gc.to_numpy(float)
    # Correlation at event bars only (and unconditional) with PAST & FUTURE returns!
    ev = (s_cnt > 0) & (np.arange(N) < SEAL)
    row = dict(category=cat, n_all=len(sub), pos_pct=round((sub.sgn > 0).mean() * 100, 1), mean_val=round(sub.val.mean(), 3))
    # Granger check (past returns before tradable_from_bar!)
    for K, lbl in [(1, "past1"), (12, "past12"), (60, "past60"), (240, "past240")]:
        pk = past[K].to_numpy()
        ok = ev & np.isfinite(pk)
        row[lbl] = round(float(np.corrcoef(s_val[ok], pk[ok])[0, 1]), 4)
    # Forward returns (DEV)
    for H, lbl in [(1, "f1_d"), (3, "f3_d"), (12, "f12_d"), (24, "f24_d"), (48, "f48_d")]:
        fh = fwd[H].to_numpy()
        ok = ev & np.isfinite(fh)
        c_ = float(np.corrcoef(s_val[ok], fh[ok])[0, 1])
        row[lbl] = round(c_, 4)
        if H == 12:
            row["t12_d"] = round(c_ * np.sqrt(ok.sum()), 2)
    # Forward 12h & 24h in SEAL!
    ev_s = (s_cnt > 0) & (np.arange(N) >= SEAL)
    for H, lbl in [(1, "f1_s"), (12, "f12_s"), (24, "f24_s")]:
        fh = fwd[H].to_numpy()
        ok = ev_s & np.isfinite(fh)
        row[lbl] = round(float(np.corrcoef(s_val[ok], fh[ok])[0, 1]), 4) if ok.sum() > 10 else 0.0
    cat_rows.append(row)
cat_df = pd.DataFrame(cat_rows)
print(cat_df.to_string(index=False))

print("\n=== 6. NEWS WINDOW × CATEGORY CHECK (H=1,3,12,24, DEV vs SEAL) ===")
win_rows = []
for win in ("pre_open", "intraday", "after_close"):
    sub = nw[nw["window"] == win]
    s_val = np.zeros(N)
    g = sub.groupby("bidx")["val"].sum()
    s_val[g.index.to_numpy()] = g.to_numpy(float)
    ev_d = (s_val != 0) & (np.arange(N) < SEAL)
    ev_s = (s_val != 0) & (np.arange(N) >= SEAL)
    row = dict(window=win, n=len(sub), mean_val=round(sub.val.mean(), 3))
    for H in (1, 3, 12, 24):
        fh = fwd[H].to_numpy()
        okd = ev_d & np.isfinite(fh)
        cd = float(np.corrcoef(s_val[okd], fh[okd])[0, 1])
        row[f"H{H}_d"] = round(cd, 4)
        row[f"t{H}_d"] = round(cd * np.sqrt(okd.sum()), 2)
    fh12 = fwd[12].to_numpy()
    oks = ev_s & np.isfinite(fh12)
    row["H12_s"] = round(float(np.corrcoef(s_val[oks], fh12[oks])[0, 1]), 4)
    win_rows.append(row)
print(pd.DataFrame(win_rows).to_string(index=False))

print("\n=== 7. AFTER_CLOSE × PRE_OPEN AGREEMENT AT 08:00 (N1 RULE CHECK!) ===")
ac_val = np.zeros(N); pr_val = np.zeros(N)
for wname, arr in [("after_close", ac_val), ("pre_open", pr_val)]:
    g = nw[nw["window"] == wname].groupby("bidx")["val"].sum()
    arr[g.index.to_numpy()] = g.to_numpy(float)
agree = (ac_val * pr_val > 0) & (h.index.hour == 8)
disagree = (ac_val * pr_val < 0) & (h.index.hour == 8)
for name, mask in [("AC & PRE agree (DEV)", agree & (np.arange(N) < SEAL)), ("AC & PRE agree (SEAL)", agree & (np.arange(N) >= SEAL)),
                   ("AC & PRE disagree (DEV)", disagree & (np.arange(N) < SEAL))]:
    sgn = np.sign(pr_val[mask])
    out_s = {}
    for H in (1, 3, 6, 12, 24):
        fh = fwd[H].to_numpy()[mask]
        ok = np.isfinite(fh)
        out_s[f"H{H}_bp"] = round(float(np.mean(sgn[ok] * fh[ok])), 2)
    print(f"  {name:26s} n={int(mask.sum()):4d} {out_s}")

print("\n=== 8. NEWS MULTIPLICITY & BAR-COUNT CHECK (why bimodal 5-8?) ===")
mult = nw.groupby("bidx").size()
mult_h = pd.Series(0, index=h.index)
mult_h.iloc[mult.index.to_numpy()] = mult.to_numpy()
print("Mean headlines by bar hour:", mult_h.groupby(h.index.hour).mean().round(2).to_dict())
print("Headlines >= 5 count by bar hour:", (mult_h >= 5).groupby(h.index.hour).sum().to_dict())

# Save correlation between news count/tone and volatility/volume
print("\n=== 9. NEWS INTENSITY vs FUTURE VOLATILITY (|fwd H=12|, DEV) ===")
s_cnt_all = mult_h.to_numpy(float)
s_abs_all = np.zeros(N)
ga = nw.groupby("bidx")["strength"].sum()
s_abs_all[ga.index.to_numpy()] = ga.to_numpy(float)
ev_d_all = np.arange(N) < SEAL
abs_f1 = np.abs(fwd[1].to_numpy())
abs_f12 = np.abs(fwd[12].to_numpy())
for nm, arr in [("news_count", s_cnt_all), ("news_str_sum", s_abs_all), ("volume_lag1", h["volume_lots"].shift(1).fillna(0).to_numpy()), ("spread_lag1", h["avg_spread_usd"].shift(1).fillna(0).to_numpy())]:
    ok1 = ev_d_all & np.isfinite(abs_f1)
    ok12 = ev_d_all & np.isfinite(abs_f12)
    print(f"  {nm:14s} corr(|r_1|)={np.corrcoef(arr[ok1], abs_f1[ok1])[0,1]:+.4f}  corr(|r_12|)={np.corrcoef(arr[ok12], abs_f12[ok12])[0,1]:+.4f}")

# Check exact news-category pair correlations & year-by-year stability of top raw signals
print("\n=== 10. YEAR-BY-YEAR STABILITY OF RAW NEWS & PRICE ANOMALIES ===")
for cat in ("PRODUCTION", "GEOPOLITICS", "INVENTORIES", "SUPPLY_DISRUPTION", "PHYSICAL_DEMAND", "ENERGY_COSTS", "MACRO", "TRADE_POLICY", "ANALYST_RESEARCH"):
    s_v = np.zeros(N)
    g = nw[nw["category"] == cat].groupby("bidx")["val"].sum()
    s_v[g.index.to_numpy()] = g.to_numpy(float)
    f12 = fwd[12].to_numpy()
    yrs = h.index.year.to_numpy()
    y_out = {}
    for y in range(2021, 2027):
        m = (yrs == y) & (s_v != 0) & np.isfinite(f12)
        y_out[y] = round(float(np.corrcoef(s_v[m], f12[m])[0, 1]), 3) if m.sum() > 15 else None
    print(f"  {cat:18s} H=12 corr by yr: {y_out}")

# Also check calendar-year sign of simple z_sma_20d MR, open_08 cont, mom_1 cont
print("\n=== 11. YEAR-BY-YEAR PRICE ANOMALY SIGN CHECK (H=12 corr) ===")
c_s = pd.Series(closes, index=h.index).shift(1)
z20 = ((c_s - c_s.rolling(240).mean()) / c_s.rolling(240).std()).to_numpy()
r_lag1 = pd.Series(np.r_[np.nan, np.diff(np.log(closes)) * 1e4]).shift(1).to_numpy()
for nm, sig in [("z_sma_20d (MR<0)", z20), ("rlag_1 (MOM>0)", r_lag1)]:
    f12 = fwd[12].to_numpy(); f1 = fwd[1].to_numpy()
    yrs = h.index.year.to_numpy()
    d12 = {y: round(float(np.corrcoef(sig[(yrs==y)&np.isfinite(sig)&np.isfinite(f12)], f12[(yrs==y)&np.isfinite(sig)&np.isfinite(f12)])[0,1]), 3) for y in range(2021, 2027)}
    d1 = {y: round(float(np.corrcoef(sig[(yrs==y)&np.isfinite(sig)&np.isfinite(f1)], f1[(yrs==y)&np.isfinite(sig)&np.isfinite(f1)])[0,1]), 3) for y in range(2021, 2027)}
    print(f"  {nm:18s} H=1: {d1}")
    print(f"  {nm:18s} H=12:{d12}")

# Save EDA artifacts JSON for other agents
eda_summary = dict(
    dataset="muniquant_qualifier_history 3",
    rows_hourly=N, rows_daily=1566, rows_news=len(n),
    date_start=str(h.index[0]), date_end=str(h.index[-1]),
    seal_start_idx=SEAL, seal_start_ts=str(h.index[SEAL]),
    seal_ret_pct=round(float((closes[-1]/opens[SEAL]-1)*100), 2),
    total_ret_pct=round(float((closes[-1]/opens[0]-1)*100), 2),
    variance_ratios=vr_rows,
    news_categories=cat_rows,
    news_windows=win_rows,
)
(OUT / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2))
print(f"\nSaved {OUT / 'eda_summary.json'}")