"""Challenge 4 DEV-ONLY EDA (strictly first 16,752 hourly bars / 1,396 days).
Never loads or inspects the final 2,040 sealed hourly bars (170 days).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = (Path(__file__).resolve().parents[1] / "practice_chall/muniquant_qualifier_history 4")
OUT_DIR = (Path(__file__).resolve().parents[1] / "chall4_research")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEV_N = 16752
DEV_DAYS = 1396  # 16752 / 12

# Strictly read ONLY the first DEV_N hourly rows and DEV_DAYS daily rows.
h = pd.read_csv(DATA_DIR / "prices_hourly.csv", nrows=DEV_N, parse_dates=["timestamp", "bar_end"])
d = pd.read_csv(DATA_DIR / "prices_daily.csv", nrows=DEV_DAYS, parse_dates=["date"])
assert len(h) == DEV_N, f"Expected {DEV_N} hourly rows, got {len(h)}"
assert len(d) == DEV_DAYS, f"Expected {DEV_DAYS} daily rows, got {len(d)}"

last_dev_ts = h["timestamp"].iloc[-1]
last_dev_end = h["bar_end"].iloc[-1]
first_dev_ts = h["timestamp"].iloc[0]

# Read news and immediately discard anything beyond last dev bar.
n_raw = pd.read_csv(DATA_DIR / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
n = n_raw[(n_raw["tradable_from_bar"] <= last_dev_ts) & (n_raw["timestamp"] <= last_dev_end)].copy()
del n_raw
n = n.sort_values(["tradable_from_bar", "timestamp", "news_id"]).reset_index(drop=True)

print(f"=== DEV SLICE ===")
print(f"Hourly: {len(h)} rows, {first_dev_ts} -> {last_dev_ts} (bar_end {last_dev_end})")
print(f"Daily:  {len(d)} rows, {d['date'].iloc[0].date()} -> {d['date'].iloc[-1].date()}")
print(f"News:   {len(n)} rows, {n['timestamp'].iloc[0]} -> {n['timestamp'].iloc[-1]} (max tradable {n['tradable_from_bar'].max()})")

# Integrity
null_h = int(h.isna().sum().sum())
null_d = int(d.isna().sum().sum())
null_n = int(n.isna().sum().sum())
gap_max = float((h["open"].values[1:] - h["close"].values[:-1]).__abs__().max())
h_dates = h["timestamp"].dt.normalize()
d_check_close = float((h.groupby(h_dates)["close"].last().values - d["close"].values).__abs__().max())
d_check_vol = float((h.groupby(h_dates)["volume_lots"].sum().values - d["volume_lots"].values).__abs__().max())
grid_rem = float(np.abs(np.round(h["close"].values * 2) - h["close"].values * 2).max())
matched_news = int(n["tradable_from_bar"].isin(set(h["timestamp"])).sum())
print(f"\n=== INTEGRITY ===")
print(f"Nulls h/d/n: {null_h}/{null_d}/{null_n} | max(open[t]-close[t-1])={gap_max:.6f}")
print(f"Daily check close={d_check_close:.6f}, vol={d_check_vol:.6f} | grid_0.5_rem={grid_rem:.6f}")
print(f"Matched news tradable_from_bar in dev bars: {matched_news}/{len(n)}")
unmatched = n[~n["tradable_from_bar"].isin(set(h["timestamp"]))]
if len(unmatched):
    print("Unmatched news timestamps:", unmatched[["timestamp", "tradable_from_bar", "category"]].head(10).to_dict("records"))

# Returns
h["ret"] = h["close"].pct_change()
h["lret"] = np.log(h["close"]).diff()
h["hour"] = h["timestamp"].dt.hour
h["year"] = h["timestamp"].dt.year
h["date"] = h_dates
h["bar_idx"] = np.arange(len(h))
h["oc_ret"] = h["close"] / h["open"] - 1.0  # equals ret for t>=1 since open[t]==close[t-1]
r = h["lret"].dropna().values
ann_sr = lambda x: (np.mean(x) / np.std(x, ddof=1) * np.sqrt(252 * 12)) if np.std(x, ddof=1) > 0 else 0.0

print(f"\n=== MARKET SUMMARY (DEV) ===")
print(f"Price: {h['close'].iloc[0]:.2f} -> {h['close'].iloc[-1]:.2f} ({(h['close'].iloc[-1]/h['close'].iloc[0]-1)*100:+.2f}%)")
print(f"Min/Max: {h['close'].min():.2f} / {h['close'].max():.2f} | Ann vol: {np.std(r, ddof=1)*np.sqrt(252*12)*100:.2f}% | BH SR: {ann_sr(r):.2f}")
print(f"Mean hourly vol_lots: {h['volume_lots'].mean():.2f}, std: {h['volume_lots'].std():.2f}, median: {h['volume_lots'].median():.2f}")
print(f"Mean avg_spread_usd: {h['avg_spread_usd'].mean():.3f}")

print("\n=== YEARLY REGIMES ===")
for yr, g in h.groupby("year"):
    gr = g["lret"].dropna().values
    # lag1 autocorr
    ac1 = np.corrcoef(gr[:-1], gr[1:])[0, 1]
    ac12 = np.corrcoef(gr[:-12], gr[12:])[0, 1]
    g_day = g.groupby("date")["close"].last().pct_change().dropna().values
    ac_d1 = np.corrcoef(g_day[:-1], g_day[1:])[0, 1] if len(g_day) > 2 else np.nan
    ret_tot = (g["close"].iloc[-1] / g["open"].iloc[0] - 1) * 100
    ny = (n["tradable_from_bar"].dt.year == yr).sum()
    print(f"  {yr}: n={len(g):4d} ret={ret_tot:+6.2f}% px={g['close'].mean():7.1f} ann_vol={np.std(gr)*np.sqrt(3024)*100:5.2f}% "
          f"vol_lots={g['volume_lots'].mean():5.2f} ac1={ac1:+.3f} ac12={ac12:+.3f} acD1={ac_d1:+.3f} news/day={ny/(len(g)/12):.2f}")

# Variance Ratios
print("\n=== VARIANCE RATIOS VR(k) ===")
for k in [2, 3, 4, 6, 12, 24, 60, 120, 240, 480, 720, 1200]:
    rk = pd.Series(r).rolling(k).sum().dropna().values
    vr = np.var(rk, ddof=1) / (k * np.var(r, ddof=1))
    # simple homoskedastic Lo-MacKinlay SE
    se = np.sqrt(2 * (2 * k - 1) * (k - 1) / (3 * k * len(r)))
    z = (vr - 1) / se
    print(f"  k={k:4d} ({k/12:5.1f}d): VR={vr:.3f}  z={z:+.2f}")

# Forward return autocorrelation vs past return
print("\n=== PAST -> FUTURE CORR (DEV, purged) ===")
c = h["close"].values
for lb in [1, 3, 6, 12, 24, 60, 120, 240, 480]:
    past = np.log(c[lb:-12] / c[:-lb-12])
    row = []
    for fwd in [1, 3, 6, 12, 24, 60, 120, 240]:
        if lb + fwd >= len(c):
            continue
        p = np.log(c[lb:-fwd] / c[:-lb-fwd])
        f = np.log(c[lb+fwd:] / c[lb:-fwd])
        row.append(f"H{fwd}:{np.corrcoef(p, f)[0,1]:+.3f}")
    print(f"  lb={lb:3d}: " + "  ".join(row))

# Hour-of-day profile
print("\n=== HOUR OF DAY PROFILE ===")
for hr, g in h.groupby("hour"):
    gr = g["oc_ret"].values * 1e4
    yrs_pos = sum(gg["oc_ret"].mean() > 0 for _, gg in g.groupby("year"))
    print(f"  {hr:02d}:00  mean={gr.mean():+6.2f}bp  std={gr.std():6.2f}bp  vol={g['volume_lots'].mean():5.2f}  "
          f"spread={g['avg_spread_usd'].mean():.3f}  yrs>0={yrs_pos}/{h['year'].nunique()}")

# Weekday profile
print("\n=== WEEKDAY PROFILE (day open->close) ===")
d["ret"] = (d["close"] / d["open"] - 1) * 1e4
d["year"] = d["date"].dt.year
for wd in ["Mon", "Tue", "Wed", "Thu", "Fri"]:
    g = d[d["weekday"] == wd]
    yrs_pos = sum(gg["ret"].mean() > 0 for _, gg in g.groupby("year"))
    print(f"  {wd}: n={len(g):3d}  mean={g['ret'].mean():+6.2f}bp  std={g['ret'].std():6.2f}bp  vol={g['volume_lots'].mean():6.1f}  yrs>0={yrs_pos}/{d['year'].nunique()}")

# News inspection
print("\n=== NEWS HEADLINE SAMPLES & TEMPLATE CHECK ===")
print("Unique headline templates:", n["headline"].nunique(), "out of", len(n))
print("Sample headlines per category:")
for cat in sorted(n["category"].unique()):
    gc = n[n["category"] == cat]
    ex = gc[["window", "sentiment", "strength", "headline"]].head(3).to_dict("records")
    print(f"  {cat} (n={len(gc)}, {len(gc)/len(n)*100:.1f}%, uniq_hl={gc['headline'].nunique()}): {ex[0]}")
    if gc["headline"].nunique() > 4:
        for e in ex[1:]:
            print(f"      -> {e}")

print("\n=== NEWS (CATEGORY x WINDOW) BIAS & STRENGTH ===")
for cat in sorted(n["category"].unique()):
    parts = []
    for win in ["pre_open", "intraday", "after_close"]:
        sub = n[(n["category"] == cat) & (n["window"] == win)]
        if len(sub):
            pos_pct = (sub["sentiment"] == "positive").mean() * 100
            parts.append(f"{win[:3]}:n={len(sub):4d},pos={pos_pct:4.1f}%,str={sub['strength'].mean():.2f}")
    print(f"  {cat:18s} " + " | ".join(parts))

# Hourly immediate impact of news by (category, window, sentiment)
bar_ts_to_idx = {ts: i for i, ts in enumerate(h["timestamp"])}
n["bar_idx"] = n["tradable_from_bar"].map(bar_ts_to_idx)
n_m = n.dropna(subset=["bar_idx"]).copy()
n_m["bar_idx"] = n_m["bar_idx"].astype(int)
n_m["sgn"] = np.where(n_m["sentiment"] == "positive", 1.0, -1.0)
# Forward returns from open of tradable_from_bar (= close[bar_idx - 1])
open_px = h["open"].values
close_px = h["close"].values
for H in [1, 3, 6, 12, 24, 60]:
    valid = n_m["bar_idx"].values + H - 1 < DEV_N
    retH = np.full(len(n_m), np.nan)
    bi = n_m["bar_idx"].values[valid]
    retH[valid] = (close_px[bi + H - 1] / open_px[bi] - 1.0) * 1e4
    n_m[f"r{H}"] = retH

print("\n=== NEWS SIGNED FORWARD RETURN (bp, sgn * rH) BY CATEGORY x WINDOW ===")
for cat in sorted(n_m["category"].unique()):
    for win in ["pre_open", "intraday", "after_close"]:
        sub = n_m[(n_m["category"] == cat) & (n_m["window"] == win)]
        if len(sub) < 50:
            continue
        vals = []
        for H in [1, 3, 12, 24]:
            v = (sub["sgn"] * sub[f"r{H}"]).dropna()
            se = v.std() / np.sqrt(len(v)) if len(v) > 1 else np.nan
            vals.append(f"H{H}:{v.mean():+6.2f}({v.mean()/se:+.1f})")
        # raw pos vs neg mean r12
        pos_r = sub[sub["sgn"] > 0]["r12"].mean()
        neg_r = sub[sub["sgn"] < 0]["r12"].mean()
        print(f"  {cat:17s} {win:11s} n={len(sub):4d} | " + " ".join(vals) + f" | raw12(+/-)={pos_r:+5.1f}/{neg_r:+5.1f}")

# Check news count per bar and day
n_bar_cnt = n_m.groupby("bar_idx").size()
print("\n=== NEWS TIMING DISTRIBUTION ===")
print("Bars with >=1 news:", len(n_bar_cnt), "/", DEV_N, f"({len(n_bar_cnt)/DEV_N*100:.1f}%)")
print("Mean news by tradable hour:")
h["n_cnt"] = h["bar_idx"].map(n_bar_cnt).fillna(0)
for hr, g in h.groupby("hour"):
    print(f"  {hr:02d}:00  mean_news={g['n_cnt'].mean():.2f}  max={int(g['n_cnt'].max())}  frac>0={(g['n_cnt']>0).mean()*100:.1f}%")

# Year-by-year stability of top category signed H12 returns
n_m["year"] = n_m["tradable_from_bar"].dt.year
print("\n=== NEWS SIGNED H12 RETURN BY YEAR (ALL WINDOWS) ===")
for cat in sorted(n_m["category"].unique()):
    gc = n_m[n_m["category"] == cat]
    yrs = []
    for yr in sorted(n_m["year"].unique()):
        gy = gc[gc["year"] == yr]
        v = (gy["sgn"] * gy["r12"]).dropna()
        yrs.append(f"{yr}:{v.mean():+5.1f}" if len(v) > 20 else f"{yr}:  n/a")
    print(f"  {cat:18s} " + " | ".join(yrs))

# Check news volume & category frequency by year
print("\n=== NEWS CATEGORY SHARE BY YEAR (%) ===")
ct = pd.crosstab(n_m["year"], n_m["category"], normalize="index") * 100
print(ct.round(1).to_string())

# Check headline exact text unique set if small
if n["headline"].nunique() <= 40:
    print("\n=== ALL UNIQUE HEADLINES ===")
    print(n["headline"].value_counts().to_string())

# Check correlation between strength and magnitude/return
print("\n=== STRENGTH vs |r1|, |r12|, sgn*r1, sgn*r12 ===")
for q_lbl, sub in [("str<0.33", n_m[n_m["strength"] < 0.33]), ("0.33-0.67", n_m[(n_m["strength"] >= 0.33) & (n_m["strength"] < 0.67)]), ("str>=0.67", n_m[n_m["strength"] >= 0.67])]:
    print(f"  {q_lbl:10s} n={len(sub):5d} | sgn*r1={(sub['sgn']*sub['r1']).mean():+5.2f}bp  sgn*r12={(sub['sgn']*sub['r12']).mean():+6.2f}bp  |r1|={sub['r1'].abs().mean():5.2f}bp  |r12|={sub['r12'].abs().mean():5.2f}bp")

# News-to-news lead-lag / co-occurrence check at bar & day level
n_m["day_idx"] = n_m["bar_idx"] // 12
day_cat = n_m.pivot_table(index="day_idx", columns="category", values="sgn", aggfunc="sum", fill_value=0.0)
print("\n=== SAME-DAY CATEGORY SIGNED-SUM CORR (top |corr| > 0.08) ===")
cols = list(day_cat.columns)
corr = day_cat.corr()
pairs = []
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        c_val = corr.iloc[i, j]
        if abs(c_val) > 0.05:
            pairs.append((abs(c_val), cols[i], cols[j], c_val))
for _, a, b, v in sorted(pairs, reverse=True)[:20]:
    print(f"  {a:18s} <-> {b:18s}: {v:+.3f}")

print("\n=== LAG-1 DAY CATEGORY CORR (cat1[d] -> cat2[d+1], |corr| > 0.05) ===")
d_full = day_cat.reindex(range(DEV_DAYS), fill_value=0.0)
lpairs = []
for a in cols:
    for b in cols:
        cv = np.corrcoef(d_full[a].values[:-1], d_full[b].values[1:])[0, 1]
        if abs(cv) > 0.05:
            lpairs.append((abs(cv), a, b, cv))
for _, a, b, v in sorted(lpairs, reverse=True)[:25]:
    print(f"  {a:18s}[d] -> {b:18s}[d+1]: {v:+.3f}")

print("\n=== CHECK RETURN REACTION TO DAY-LEVEL PAST NEWS (d-1..d) & SAME-BAR ===")
# Day open->close ret aligned with day_idx
d_ret = (d["close"].values / d["open"].values - 1.0) * 1e4
d_ret_fwd1 = np.r_[d_ret[1:], np.nan]
for cat in cols:
    x = d_full[cat].values
    c0 = np.corrcoef(x, d_ret)[0, 1]
    c1 = np.corrcoef(x[:-1], d_ret[1:])[0, 1]
    c2 = np.corrcoef(x[:-2], d_ret[2:])[0, 1]
    # after_close of day d-1 -> day d
    ac_x = n_m[(n_m["category"] == cat) & (n_m["window"] == "after_close")].groupby("day_idx")["sgn"].sum().reindex(range(DEV_DAYS), fill_value=0.0).values
    po_x = n_m[(n_m["category"] == cat) & (n_m["window"] == "pre_open")].groupby("day_idx")["sgn"].sum().reindex(range(DEV_DAYS), fill_value=0.0).values
    in_x = n_m[(n_m["category"] == cat) & (n_m["window"] == "intraday")].groupby("day_idx")["sgn"].sum().reindex(range(DEV_DAYS), fill_value=0.0).values
    print(f"  {cat:18s} | day0={c0:+.3f} d+1={c1:+.3f} d+2={c2:+.3f} | po->d0={np.corrcoef(po_x,d_ret)[0,1]:+.3f} ac->d0={np.corrcoef(ac_x,d_ret)[0,1]:+.3f} in->d0={np.corrcoef(in_x,d_ret)[0,1]:+.3f} in->d+1={np.corrcoef(in_x[:-1],d_ret[1:])[0,1]:+.3f}")

# Check exact timestamp -> tradable_from_bar offset and news clustering
print("\n=== CHECK IF PRIOR-DAY 08:00 NEWS OR INTRADAY NEWS DRIVES NEXT BAR ===")
for cat in cols:
    sub = n_m[n_m["category"] == cat]
    # reaction from bar open to close[bar+11] split by strength sign
    ac_po = sub[sub["window"].isin(["after_close", "pre_open"])]
    intra = sub[sub["window"] == "intraday"]
    print(f"  {cat:18s} | ac/po n={len(ac_po):4d} r1={((ac_po['sgn']*ac_po['r1']).mean()):+6.2f} r12={((ac_po['sgn']*ac_po['r12']).mean()):+6.2f} r24={((ac_po['sgn']*ac_po['r24']).mean()):+6.2f} | "
          f"intra n={len(intra):4d} r1={((intra['sgn']*intra['r1']).mean()):+6.2f} r12={((intra['sgn']*intra['r12']).mean()):+6.2f} r24={((intra['sgn']*intra['r24']).mean()):+6.2f}")

# Check raw price reaction (not multiplied by sgn!) for pre_open/after_close/intraday pos vs neg
print("\n=== CHECK DELAYED / OPPOSITE / MEAN-REVERTING NEWS (bar+1..bar+12, bar+12..bar+60) ===")
for cat in cols:
    sub = n_m[n_m["category"] == cat]
    bi = sub["bar_idx"].values
    valid = bi + 60 < DEV_N
    bi, sgn = bi[valid], sub["sgn"].values[valid]
    r_0_1 = (close_px[bi] / open_px[bi] - 1) * 1e4
    r_1_12 = (close_px[bi + 11] / close_px[bi] - 1) * 1e4
    r_12_24 = (close_px[bi + 23] / close_px[bi + 11] - 1) * 1e4
    r_24_60 = (close_px[bi + 59] / close_px[bi + 23] - 1) * 1e4
    print(f"  {cat:18s} | [0,1]={np.mean(sgn*r_0_1):+6.2f} [1,12]={np.mean(sgn*r_1_12):+6.2f} [12,24]={np.mean(sgn*r_12_24):+6.2f} [24,60]={np.mean(sgn*r_24_60):+6.2f}")

# Also check if news occurs BEFORE price moves (i.e. does return before news predict news sentiment?)
print("\n=== REVERSE CHECK: DOES PAST r[-12..0] PREDICT NEWS SENTIMENT? ===")
for cat in cols:
    sub = n_m[n_m["category"] == cat]
    bi = sub["bar_idx"].values
    valid = bi >= 12
    bi, sgn = bi[valid], sub["sgn"].values[valid]
    rp = (open_px[bi] / open_px[bi - 12] - 1) * 1e4
    print(f"  {cat:18s} | corr(past_r12, sgn)={np.corrcoef(rp, sgn)[0,1]:+.3f}  mean(past_r12|pos)={rp[sgn>0].mean():+6.1f}  mean(past_r12|neg)={rp[sgn<0].mean():+6.1f}")
