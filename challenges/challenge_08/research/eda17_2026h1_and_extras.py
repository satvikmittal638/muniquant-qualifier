import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "research"
h = pd.read_csv(BASE / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).sort_values("timestamp").reset_index(drop=True)
n = pd.read_csv(BASE / "news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)

h["ret"] = h["close"] / h["open"] - 1.0
h["hour"] = h["timestamp"].dt.hour
h["date"] = h["timestamp"].dt.date
h["year"] = h["timestamp"].dt.year
h["hy"] = h["year"].astype(str) + np.where(h["timestamp"].dt.month <= 6, "H1", "H2")
h["bar_idx"] = np.arange(len(h))
ts_to_idx = dict(zip(h["timestamp"], h["bar_idx"]))
n["t_idx"] = n["tradable_from_bar"].map(ts_to_idx)
n_in = n.dropna(subset=["t_idx"]).copy()
n_in["t_idx"] = n_in["t_idx"].astype(int)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)

d_idx = h.index[h["hour"] == 8].values
dates = h.loc[d_idx, "date"].values
n_days = len(d_idx)
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)

ene_pre = n_in[(n_in.category=="ENERGY_COSTS")&(n_in.window=="pre_open")]
cols = {
    "date": dates, "year": h.loc[d_idx, "year"].values,
    "hy": h.loc[d_idx, "hy"].values,
    "dow": pd.to_datetime(dates).dayofweek,
    "open": h["open"].values[d_idx], "close": h["close"].values[d_idx + 11],
    "rday": h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0,
    "ENE_pre_s": ene_pre.groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).astype(int).values,
}
for j in range(12):
    cols[f"r{j}"] = h["ret"].values[d_idx + j]
for c, w, s, nm in [("INVENTORIES","pre_open","negative","I"), ("MACRO","pre_open","negative","M"), ("PRODUCTION","after_close","positive","P")]:
    sw = n_in[(n_in.category==c)&(n_in.window==w)&(n_in.sentiment==s)]
    cols[nm] = (sw.groupby("d").size().reindex(range(n_days), fill_value=0).values >= 1).astype(int)
df = pd.DataFrame(cols)
df["bomb_m"] = ((df.year<=2024)&(df.dow==0)&(df.M==0)).astype(int)
df["bomb_w"] = ((df.year<=2024)&(df.dow==2)&(df.P==0)).astype(int)
df["bomb_f"] = ((df.year<=2024)&(df.dow==4)&(df.I==0)).astype(int)
g21_m = df.year.between(2021, 2024)
Xb = np.column_stack([np.ones(g21_m.sum()), df.loc[g21_m, ["bomb_m","bomb_w","bomb_f"]].values])
df["res_d"] = df["rday"].values
df.loc[g21_m, "res_d"] = df.loc[g21_m, "rday"].values - Xb @ np.linalg.lstsq(Xb, df.loc[g21_m, "rday"].values, rcond=None)[0]

print("=== 1. CHECK `FRI ENE_pre_s` -> MONDAY (lag t+1) IN 2021-24 vs 2025-26! ===")
df["mon_after_ene"] = np.where(df.dow==0, df["ENE_pre_s"].shift(1), np.nan)
for lbl, m in [("2021-24", g21_m), ("2025-26", df.year>=2025), ("ALL", df.year>=2021)]:
    g = df[m & (df.dow==0) & df.mon_after_ene.notna()]
    r = np.corrcoef(-g.mon_after_ene, g.res_d)[0, 1]
    t = r * np.sqrt(len(g))
    nz = g[g.mon_after_ene != 0]
    tr = -np.sign(nz.mon_after_ene) * nz.res_d * 1e4
    print(f"  {lbl:8s} MON after FRI ENE_pre_s: r={r:+.3f}(t={t:+.2f}) | trade n={len(tr)} gross={tr.mean():+.1f}bps hit={(tr>0).mean():.2f}")
    # Also hourly on MON!
    print("    MON hourly corr:", " ".join(f"{8+j:02d}:{np.corrcoef(-g.mon_after_ene, g[f'r{j}'])[0,1]:+.2f}" for j in range(12)))

print("\n=== 2. CHECK `2026H1` 4-DAY CYCLE: IS IT A *REAL* OSCILLATION OR ONE-OFF REGIME? ===")
# Compute rolling 60-day T=4d alt-even score across ALL 6 years!
rd = df["res_d"].values
roll_4d = np.full(n_days, np.nan)
roll_L2 = np.full(n_days, np.nan)
roll_L1 = np.full(n_days, np.nan)
for i in range(60, n_days):
    w = rd[i-60:i]
    roll_L1[i] = np.corrcoef(w[:-1], w[1:])[0,1]
    roll_L2[i] = np.corrcoef(w[:-2], w[2:])[0,1]
    roll_4d[i] = np.mean([np.corrcoef(w[:-l], w[l:])[0,1] * (-1 if (l//2)%2==1 else 1) for l in [2,4,6,8,12]])
df["roll_4d"] = roll_4d
df["roll_L2"] = roll_L2
df["roll_L1"] = roll_L1
# Print max & mean of roll_4d in each half-year
print("Rolling 60d T=4d score by half-year:")
for hy, g in df[df.year>=2021].groupby("hy"):
    print(f"  {hy}: mean={g.roll_4d.mean():+.3f} max={g.roll_4d.max():+.3f} min={g.roll_4d.min():+.3f} | L1={g.roll_L1.mean():+.3f} L2={g.roll_L2.mean():+.3f}")

# Check exact 2026H1 price series in 4-day chunks AND test `T=3.9d` wave fit!
g26 = df[df.year>=2025].copy()
t_idx = np.arange(len(g26))
print("\nExact sinusoidal fit on 2025-26 `rday` (grid T=2.0..15.0 days):")
best = []
for T in np.linspace(2.1, 15.0, 260):
    w = 2 * np.pi / T
    X = np.column_stack([np.cos(w*t_idx), np.sin(w*t_idx)])
    y = g26["rday"].values
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r2 = 1 - np.var(y - X@b) / np.var(y)
    best.append((r2, T))
for r2, T in sorted(best, reverse=True)[:10]:
    print(f"  T={T:.2f}d: R2={r2:.4f}")

# Check 2025-26 daily ACF by rolling quarter!
print("\n2025-26 exact quarterly ACF (L1, L2, L4, L6, L8, L12):")
df["qtr"] = df["year"].astype(str) + "Q" + ((pd.to_datetime(df["date"]).dt.month - 1) // 3 + 1).astype(str)
for q, g in df[df.year>=2025].groupby("qtr"):
    y = g["rday"].values
    print(f"  {q} (n={len(y):2d}, sd={y.std()*1e4:5.1f}): " + " ".join(f"L{l}:{np.corrcoef(y[:-l], y[l:])[0,1]:+.2f}" for l in [1,2,4,6,8,12]))

print("\n=== 3. CHECK `high/low` RANGE, WICKS, PARKINSON VOL, & `vol_resid` vs NEXT-DAY / NEXT-HOUR RETURN ===")
bar_cnt = n_in.groupby("t_idx").size().reindex(range(len(h)), fill_value=0).values
h["has_news"] = (bar_cnt > 0).astype(int)
h["rng"] = (h["high"] - h["low"]) / h["open"]
h["clv"] = np.where(h["high"]>h["low"], (h["close"]-h["low"])/(h["high"]-h["low"])-0.5, 0.0)
h["uwick"] = (h["high"] - np.maximum(h["open"], h["close"])) / h["open"]
h["lwick"] = (np.minimum(h["open"], h["close"]) - h["low"]) / h["open"]
h["wick_imb"] = h["lwick"] - h["uwick"]
h["vol_adj"] = h["volume_lots"] / h.groupby(["hour","has_news"])["volume_lots"].transform("mean")
h["spr_adj"] = h["avg_spread_usd"] / h.groupby(["hour","has_news"])["avg_spread_usd"].transform("mean")
# Daily aggregates
d_rng = (h["high"].values.reshape(-1,12).max(axis=1) - h["low"].values.reshape(-1,12).min(axis=1)) / h["open"].values[d_idx]
d_clv = (h["close"].values[d_idx+11] - h["low"].values.reshape(-1,12).min(axis=1)) / (h["high"].values.reshape(-1,12).max(axis=1) - h["low"].values.reshape(-1,12).min(axis=1)) - 0.5
d_vol_adj = h.groupby("date")["vol_adj"].mean().reindex(dates).values
d_spr_adj = h.groupby("date")["spr_adj"].mean().reindex(dates).values
d_wick = h.groupby("date")["wick_imb"].sum().reindex(dates).values
df["d_rng_p1"] = pd.Series(d_rng).shift(1)
df["d_clv_p1"] = pd.Series(d_clv).shift(1)
df["d_clv_p2"] = pd.Series(d_clv).shift(2)
df["d_vol_p1"] = pd.Series(d_vol_adj).shift(1)
df["d_spr_p1"] = pd.Series(d_spr_adj).shift(1)
df["d_wick_p1"] = pd.Series(d_wick).shift(1)
df["d_wick_p2"] = pd.Series(d_wick).shift(2)
for col in ["d_rng_p1","d_clv_p1","d_clv_p2","d_vol_p1","d_spr_p1","d_wick_p1","d_wick_p2"]:
    g1 = df[g21_m].dropna(subset=[col]); g2 = df[df.year>=2025].dropna(subset=[col])
    c1 = np.corrcoef(g1[col], g1["res_d"])[0,1]; c2 = np.corrcoef(g2[col], g2["res_d"])[0,1]
    print(f"  {col:10s} -> res_d: 21-24={c1:+.3f}({c1*np.sqrt(len(g1)):+.1f})  25-26={c2:+.3f}({c2*np.sqrt(len(g2)):+.1f})")

# Check exact *PRICE* vs *NEWS* volatility formula (does high news count predict higher vol tomorrow?)
df["d_ncnt"] = n_in.groupby("d").size().reindex(range(n_days), fill_value=0).values
df["d_abs"] = df["res_d"].abs()
df["d_abs_p1"] = df["d_abs"].shift(1)
df["d_abs_p2"] = df["d_abs"].shift(2)
df["d_abs_p5"] = df["d_abs"].shift(1).rolling(5).mean()
ok = df.d_abs_p5.notna() & (df.year>=2021)
print("\nVolatility persistence (res_d):")
print("  corr(|res_d[t-1]|, |res_d[t]|):", round(np.corrcoef(df.loc[ok,"d_abs_p1"], df.loc[ok,"d_abs"])[0,1], 3))
print("  corr(MA5|res_d|, |res_d[t]|):", round(np.corrcoef(df.loc[ok,"d_abs_p5"], df.loc[ok,"d_abs"])[0,1], 3))
print("  corr(d_ncnt, |res_d|):", round(np.corrcoef(df.loc[ok,"d_ncnt"], df.loc[ok,"d_abs"])[0,1], 3))
# Plot 2025-26 & rolling 4d & rolling vol!
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes[0,0].plot(pd.to_datetime(dates), df["roll_4d"], lw=0.9, label="60d T=4d alt-even score")
axes[0,0].axvline(pd.Timestamp("2025-01-01"), color="r", ls="--", lw=1)
axes[0,0].axhline(0, color="k", lw=0.7)
axes[0,0].set_title("Rolling 60d T=4d Oscillation Score (2021-2026)")
axes[0,0].legend(fontsize=8)

axes[0,1].plot(pd.to_datetime(dates), df["roll_L1"], lw=0.8, label="60d L1")
axes[0,1].plot(pd.to_datetime(dates), df["roll_L2"], lw=0.8, label="60d L2")
axes[0,1].axvline(pd.Timestamp("2025-01-01"), color="r", ls="--", lw=1)
axes[0,1].axhline(0, color="k", lw=0.7)
axes[0,1].set_title("Rolling 60d Daily AC1 and AC2")
axes[0,1].legend(fontsize=8)

# 2026 price zooms to see 4-day waves!
g26h1 = df[(df.date >= pd.to_datetime("2026-01-01").date()) & (df.date <= pd.to_datetime("2026-06-30").date())]
axes[1,0].plot(pd.to_datetime(g26h1["date"]), g26h1["open"].values, marker="o", ms=2.5, lw=0.9)
axes[1,0].set_title("2026H1 Daily Open Price (inspect oscillation)")

# Rolling 30-day hourly vol
rvol = pd.Series(h["ret"].values).rolling(360).std() * 1e4
axes[1,1].plot(h["timestamp"], rvol, lw=0.9)
axes[1,1].axvline(pd.Timestamp("2025-01-01"), color="r", ls="--", lw=1)
axes[1,1].set_title("Rolling 30-Day Hourly Volatility (bps)")
plt.tight_layout()
plt.savefig(OUT / "eda17_cycle_and_vol.png", dpi=140)
print(f"Saved {OUT / 'eda17_cycle_and_vol.png'}")
