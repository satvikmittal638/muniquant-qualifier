import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import lightgbm as lgb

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
n_in["pos"] = (n_in["sentiment"] == "positive").astype(float)
n_in["neg"] = (n_in["sentiment"] == "negative").astype(float)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)

d_idx = h.index[h["hour"] == 8].values
dates = h.loc[d_idx, "date"].values
years = h.loc[d_idx, "year"].values
n_days = len(d_idx)
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)

cols = {
    "date": dates, "year": years,
    "open": h["open"].values[d_idx],
    "close": h["close"].values[d_idx + 11],
    "rday": h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0,
    "r08": h["ret"].values[d_idx],
    "r09_19": h["close"].values[d_idx + 11] / h["open"].values[d_idx + 1] - 1.0,
    "r_prev": np.insert((h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0)[:-1], 0, np.nan),
    "r_prev2": np.insert((h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0)[:-2], 0, [np.nan, np.nan]),
}
for j in range(12):
    cols[f"r{j}"] = h["ret"].values[d_idx + j]
cats = sorted(n_in["category"].unique())
for c in cats:
    sub = n_in[n_in["category"] == c]
    for w in ["after_close", "pre_open", "intraday"]:
        sw = sub[sub["window"] == w]
        t = f"{c[:3]}_{w[:3]}"
        cols[f"{t}_p"] = sw.groupby("d")["pos"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{t}_n"] = sw.groupby("d")["neg"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{t}_s"] = cols[f"{t}_p"] - cols[f"{t}_n"]
        cols[f"{t}_c"] = cols[f"{t}_p"] + cols[f"{t}_n"]
df = pd.DataFrame(cols)
df["I"] = (df["INV_pre_n"] >= 1).astype(int)
df["M"] = (df["MAC_pre_n"] >= 1).astype(int)
df["P"] = (df["PRO_aft_p"] >= 1).astype(int)
df["E"] = (df["ENE_pre_n"] >= 1).astype(int)
df["not111"] = (~((df.I==1)&(df.M==1)&(df.P==1))).astype(int)
df["sc"] = (1 - df["I"]) - (1 - df["M"]) - (1 - df["P"])

print("=== 1. EXACT CHANGEPOINT SCAN (SPLIT AT DAY k, CHECK 2024-06..2025-06) ===")
# Log-likelihood proxy: for day t in [0..k), offC & sc->rday is ON; for [k..N), OFF
R = df[[f"r{j}" for j in range(12)]].values
# Per-day intraday variance-ratio proxy: (sum_r)^2 - sum(r^2) = 2 * sum_{i<j} r_i r_j
cross_prod = ((R.sum(axis=1)**2 - (R**2).sum(axis=1)) * 1e8)  # bps^2
sc_r = df["sc"].values * df["rday"].values * 1e4
# Find k maximizing mean(cross_prod[:k]) - mean(cross_prod[k:]) weighted by sqrt(k*(N-k))
t_cp, t_sc = [], []
for k in range(200, n_days - 100):
    t1 = (cross_prod[:k].mean() - cross_prod[k:].mean()) / np.sqrt(cross_prod[:k].var()/k + cross_prod[k:].var()/(n_days-k))
    t2 = (sc_r[:k].mean() - sc_r[k:].mean()) / np.sqrt(sc_r[:k].var()/k + sc_r[k:].var()/(n_days-k))
    t_cp.append((k, df["date"].iloc[k], t1, t2))
best_cp = max(t_cp, key=lambda x: x[2])
best_sc = max(t_cp, key=lambda x: x[3])
print(f"Best changepoint in cross_prod: k={best_cp[0]} ({best_cp[1]}) t={best_cp[2]:.2f}")
print(f"Best changepoint in sc*rday:    k={best_sc[0]} ({best_sc[1]}) t={best_sc[3]:.2f}")

# Print rolling 20-day cross_prod / var around 2024-10 to 2025-04!
df["cp"] = cross_prod
df["sum_r2"] = (R**2).sum(axis=1) * 1e8
print("\nExact bi-weekly cross_prod / sum_r2 around 2024-09 to 2025-05:")
sub = df[(df["date"] >= pd.to_datetime("2024-09-01").date()) & (df["date"] <= pd.to_datetime("2025-05-01").date())]
for i in range(0, len(sub), 10):
    blk = sub.iloc[i:i+10]
    ratio = blk["cp"].sum() / blk["sum_r2"].sum()
    sr = blk["rday"].values * 1e4
    sc_b = blk["sc"].values
    print(f"  {blk['date'].iloc[0]}..{blk['date'].iloc[-1]}  cp/r2={ratio:+.3f}  dstd={sr.std():5.1f}  sc*r={((sc_b*sr).mean()):+6.1f}")

print("\n=== 2. CHECK *WHOLE* 2021-2026: 100-DAY BLOCKS OF cross_prod/sum_r2, sc*rday, hourly AC1, daily AC1/AC2, PRICE ===")
print(f"{'block':23s} {'price':>6s} {'hstd':>5s} {'dstd':>5s} {'cp/r2':>6s} {'sc*r':>6s} {'r_sc':>6s} {'dAC1':>6s} {'dAC2':>6s} {'offC_111':>8s} {'offC_not':>8s}")
for i in range(0, n_days, 65):
    blk = df.iloc[i:i+65]
    if len(blk) < 30: continue
    ratio = blk["cp"].sum() / blk["sum_r2"].sum()
    sr = blk["rday"].values * 1e4
    r_sc = np.corrcoef(blk["sc"], sr)[0, 1] if blk["sc"].std() > 0 else 0
    Rb = blk[[f"r{j}" for j in range(12)]].values
    hstd = Rb.std() * 1e4
    dac1 = np.corrcoef(sr[:-1], sr[1:])[0, 1]
    dac2 = np.corrcoef(sr[:-2], sr[2:])[0, 1]
    m111 = (blk.I==1)&(blk.M==1)&(blk.P==1)
    c111 = np.corrcoef(blk.loc[m111, [f"r{j}" for j in range(12)]].values.T)[np.triu_indices(12,1)].mean() if m111.sum()>10 else np.nan
    cnot = np.corrcoef(blk.loc[~m111, [f"r{j}" for j in range(12)]].values.T)[np.triu_indices(12,1)].mean() if (~m111).sum()>10 else np.nan
    print(f"{str(blk['date'].iloc[0])}..{str(blk['date'].iloc[-1])} {blk['open'].iloc[0]:6.0f} {hstd:5.1f} {sr.std():5.1f} {ratio:+6.3f} {(blk['sc'].values*sr).mean():+6.1f} {r_sc:+6.3f} {dac1:+6.3f} {dac2:+6.3f} {c111:+8.3f} {cnot:+8.3f}")

print("\n=== 3. DECOMPOSE 2021-2024 `rday` EXACTLY: IS `not111` A DISCRETE +/- DRIFT? CHECK HISTOGRAM! ===")
g21 = df[df["date"] < pd.to_datetime("2025-01-01").date()].copy()
g25 = df[df["date"] >= pd.to_datetime("2025-01-01").date()].copy()
bins = np.arange(-550, 600, 50)
print("Histogram of rday (bps) in 50-bp bins (2021-2024):")
for lbl, m in [
    ("111", (g21.I==1)&(g21.M==1)&(g21.P==1)),
    ("011", (g21.I==0)&(g21.M==1)&(g21.P==1)),
    ("101", (g21.I==1)&(g21.M==0)&(g21.P==1)),
    ("110", (g21.I==1)&(g21.M==1)&(g21.P==0)),
    ("100", (g21.I==1)&(g21.M==0)&(g21.P==0)),
    ("010", (g21.I==0)&(g21.M==1)&(g21.P==0)),
    ("001", (g21.I==0)&(g21.M==0)&(g21.P==1)),
]:
    cnt, _ = np.histogram(g21.loc[m, "rday"]*1e4, bins=bins)
    print(f"  {lbl} (n={m.sum():3d}): " + " ".join(f"{c:2d}" for c in cnt))
print("  bin edges:  " + " ".join(f"{b:3d}" for b in bins[:-1]))

# Also print 2025-26 histogram of ALL days
cnt25, _ = np.histogram(g25["rday"]*1e4, bins=bins)
print(f"  25+ (n={len(g25):3d}): " + " ".join(f"{c:2d}" for c in cnt25))

print("\n=== 4. *WAIT A SECOND!* CHECK `rday` DISTRIBUTION FOR `ENE_pre_n`, `ENE_aft`, `INV_aft`, `MAC_aft`, `PRO_pre` IN `2021-24` AND `2025-26`! ===")
# Check `rday` and `cp` for every single one of the 12 big4 (cat, win, sent) counts!
for lbl, g in [("2021-24", g21), ("2025-26", g25)]:
    print(f"\n  {lbl} OLS of rday (bps) on all 24 big4 counts (aft/pre/int x p/n) — only |t|>1.8:")
    b4 = ["INV","MAC","PRO","ENE"]
    cols_x = [f"{c}_{w}_{s}" for c in b4 for w in ["aft","pre","int"] for s in ["p","n"]]
    X = np.column_stack([np.ones(len(g))] + [g[col].values for col in cols_x])
    y = g["rday"].values * 1e4
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ b
    se = np.sqrt(np.diag(np.sum(res**2)/(len(y)-X.shape[1]) * np.linalg.inv(X.T @ X)))
    t = b / se
    print(f"    R2={1-np.var(res)/np.var(y):.4f}")
    for i, col in enumerate(cols_x, 1):
        if abs(t[i]) > 1.8:
            print(f"    {col:10s}: {b[i]:+6.1f} bps (t={t[i]:+5.2f})")

print("\n=== 5. *WAIT A SECOND!!* IN `2021-24`, CHECK `cp` (INTRADAY DRIFT MAGNITUDE) vs `I, M, P, E`! ===")
for lbl, m in [("111", (g21.I==1)&(g21.M==1)&(g21.P==1)), ("011", (g21.I==0)&(g21.M==1)&(g21.P==1)), ("101", (g21.I==1)&(g21.M==0)&(g21.P==1)), ("110", (g21.I==1)&(g21.M==1)&(g21.P==0)), ("100", (g21.I==1)&(g21.M==0)&(g21.P==0))]:
    gg = g21[m]
    print(f"  {lbl}: n={len(gg):3d}, mean(rday)={gg.rday.mean()*1e4:+6.1f}, sd={gg.rday.std()*1e4:5.1f}, cp/r2={gg.cp.sum()/gg.sum_r2.sum():+.3f}, mean_r0={gg.r0.mean()*1e4:+5.1f}, mean_r11={gg.r11.mean()*1e4:+5.1f}")
    # Also check hourly return std inside `not111` vs `111`!
    print(f"       h_stds: {[round(gg[f'r{j}'].std()*1e4, 1) for j in range(12)]}")
    # Also check per-hour drift!
    print(f"       h_mean: {[round(gg[f'r{j}'].mean()*1e4, 1) for j in range(12)]}")

print("\n=== 6. CHECK *WHY* `111` IN 2021-24 HAS `cp/r2 > 0`? CHECK `rday` FOR `111` WITH `ENE_pre_n`, `INT` NEWS, `r_prev`, `r_prev2`, `r0..r11`! ===")
g111 = g21[(g21.I==1)&(g21.M==1)&(g21.P==1)].copy()
print("111 corr with cp (drift magnitude) — top |r|:")
for col in [c for c in g111.columns if c.endswith(("_p","_n","_c","_s"))] + ["r_prev","r_prev2","open","dow","dom"]:
    x = g111[col].values
    ok = np.isfinite(x)
    if np.std(x[ok]) == 0: continue
    r = np.corrcoef(x[ok], g111["cp"].values[ok])[0, 1]
    if abs(r) > 0.10:
        print(f"  {col:12s} -> cp: {r:+.3f}")
print("111 corr with rday — top |r|:")
for col in [c for c in g111.columns if c.endswith(("_p","_n","_c","_s"))] + ["r_prev","r_prev2","open","dow","dom"]:
    x = g111[col].values
    ok = np.isfinite(x)
    if np.std(x[ok]) == 0: continue
    r = np.corrcoef(x[ok], g111["rday"].values[ok])[0, 1]
    if abs(r) > 0.10:
        print(f"  {col:12s} -> rday: {r:+.3f}")

print("\n=== 7. CHECK `2025-2026` WITH *EVERY* FEATURE (HOURLY, DAILY, NEWS, CALENDAR, VOL, SPREAD, PRICE LEVEL, LIGHTGBM) ===")
# First check if `NEWS-ONLY LightGBM` from earlier ACTUALLY had signal on 2025-2026!
feat_bar = {}
for c in cats:
    sub = n_in[n_in["category"] == c]
    feat_bar[f"{c}_cnt"] = sub.groupby("t_idx").size().reindex(range(len(h)), fill_value=0).values
    feat_bar[f"{c}_sgn"] = sub.groupby("t_idx")["sgn"].sum().reindex(range(len(h)), fill_value=0).values
fb = pd.DataFrame(feat_bar)
b4_full = ["INVENTORIES","MACRO","PRODUCTION","ENERGY_COSTS"]
oth5 = [c for c in cats if c not in b4_full]
fb["oth5_cnt"] = fb[[f"{c}_cnt" for c in oth5]].sum(axis=1)
fb["oth5_sgn"] = fb[[f"{c}_sgn" for c in oth5]].sum(axis=1)
fb["all_sgn"] = fb[[f"{c}_sgn" for c in cats]].sum(axis=1)
fb["all_cnt"] = fb[[f"{c}_cnt" for c in cats]].sum(axis=1)
fb["big4_cnt"] = fb[[f"{c}_cnt" for c in b4_full]].sum(axis=1)
fb["big4_sgn"] = fb[[f"{c}_sgn" for c in b4_full]].sum(axis=1)
cols_lgb = {}
for c in cats + ["oth5","all","big4"]:
    cols_lgb[f"{c}_cnt"] = fb[f"{c}_cnt"]
    cols_lgb[f"{c}_sgn"] = fb[f"{c}_sgn"]
    cols_lgb[f"{c}_sgn_s12"] = fb[f"{c}_sgn"].rolling(12).sum()
    cols_lgb[f"{c}_sgn_s24"] = fb[f"{c}_sgn"].rolling(24).sum()
    cols_lgb[f"{c}_cnt_s12"] = fb[f"{c}_cnt"].rolling(12).sum()
    cols_lgb[f"{c}_cnt_s24"] = fb[f"{c}_cnt"].rolling(24).sum()
Xl = pd.DataFrame(cols_lgb)
y12 = (pd.Series(h["close"].values).shift(-11) / h["open"] - 1.0).values
tr = (h["year"].values <= 2024) & (np.arange(len(h)) >= 30) & np.isfinite(y12)
va = (h["year"].values >= 2025) & np.isfinite(y12)
ml = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                       subsample=0.8, colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1)
ml.fit(Xl[tr], y12[tr], eval_set=[(Xl[va], y12[va])], callbacks=[lgb.early_stopping(30, verbose=False)])
pv = ml.predict(Xl[va])
print(f"News-only LGBM train 21-24 -> val 25-26: corr={np.corrcoef(pv, y12[va])[0,1]:+.4f} best_iter={ml.best_iteration_}")
print("  Top features:", dict(pd.Series(ml.feature_importances_, index=Xl.columns).sort_values(ascending=False).head(12)))
# Check by quarter in 2025-26!
va_df = pd.DataFrame({"ts": h["timestamp"].values[va], "y": y12[va], "p": pv, "hr": h["hour"].values[va]})
va_df["q"] = pd.to_datetime(va_df["ts"]).dt.to_period("Q").astype(str)
for q, g in va_df.groupby("q"):
    print(f"    {q}: corr={np.corrcoef(g['p'], g['y'])[0,1]:+.3f}")
# Check on hour==8 only!
m8 = va_df["hr"] == 8
print(f"  Hour==8 only: corr={np.corrcoef(va_df.loc[m8,'p'], va_df.loc[m8,'y'])[0,1]:+.3f} (n={m8.sum()})")

# ALSO test predicting 2025-26 from FIRST HALF of 2025 -> SECOND HALF of 2026 using price/calendar/news!
print("\n=== 8. CHECK `2025-2026` HOURLY AC(1..48), DAILY AC(1..20), VARIANCE RATIO, AND HOUR-BY-HOUR CORR ===")
r25 = h[h["year"] >= 2025]["ret"].values
l25 = np.log(h[h["year"] >= 2025]["close"] / h[h["year"] >= 2025]["open"]).values
ac_hits = []
for l in range(1, 49):
    rho = np.corrcoef(r25[:-l], r25[l:])[0, 1]
    t = rho * np.sqrt(len(r25) - l)
    if abs(t) > 1.9 or l <= 12:
        ac_hits.append(f"L{l}:{rho:+.3f}({t:+.1f})")
print("2025-26 Hourly AC:", " ".join(ac_hits))
for k in [2, 3, 6, 12, 24, 36, 60, 120, 240]:
    kr = np.array([l25[i:i+k].sum() for i in range(len(l25)-k+1)])
    vr = np.var(kr, ddof=1) / (k * np.var(l25, ddof=1))
    print(f"  2025-26 VR(k={k:3d})={vr:.3f}", end="")
print()
dr25 = g25["rday"].values
print("2025-26 Daily AC:", " ".join(f"L{l}:{np.corrcoef(dr25[:-l], dr25[l:])[0,1]:+.3f}({np.corrcoef(dr25[:-l], dr25[l:])[0,1]*np.sqrt(len(dr25)-l):+.1f})" for l in [1,2,3,4,5,6,10,12]))

# 2025-26 same-day & next-day hour corr (check h=8 vs prev h=19!)
R25 = g25[[f"r{j}" for j in range(12)]].values
print("2025-26 h=08 vs prev h=19:", round(np.corrcoef(R25[:-1, 11], R25[1:, 0])[0, 1], 4))
print("2021-24 h=08 vs prev h=19:", round(np.corrcoef(g21["r11"].values[:-1], g21["r0"].values[1:])[0, 1], 4))
# Check ALL (i, j) pairs in 2025-26 same-day & next-day with |t| > 2.5
print("2025-26 significant hour-pair correlations (|t|>2.5):")
for i in range(12):
    for j in range(12):
        if j > i:
            c = np.corrcoef(R25[:, i], R25[:, j])[0, 1]
            if abs(c * np.sqrt(len(R25))) > 2.5:
                print(f"  same day h{8+i:02d}->h{8+j:02d}: {c:+.3f} (t={c*np.sqrt(len(R25)):+.2f})")
        c2 = np.corrcoef(R25[:-1, i], R25[1:, j])[0, 1]
        if abs(c2 * np.sqrt(len(R25)-1)) > 2.5:
            print(f"  next day h{8+i:02d}->h{8+j:02d}: {c2:+.3f} (t={c2*np.sqrt(len(R25)-1):+.2f})")
