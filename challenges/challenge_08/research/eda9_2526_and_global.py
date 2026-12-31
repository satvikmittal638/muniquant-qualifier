import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import lightgbm as lgb

BASE = Path(__file__).resolve().parent.parent
h = pd.read_csv(BASE / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).sort_values("timestamp").reset_index(drop=True)
n = pd.read_csv(BASE / "news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)

h["ret"] = h["close"] / h["open"] - 1.0
h["lret"] = np.log(h["close"] / h["open"])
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
n_in["val"] = n_in["sgn"] * n_in["strength"]
n_in["year"] = n_in["timestamp"].dt.year

d_idx = h.index[h["hour"] == 8].values
dates = h.loc[d_idx, "date"].values
years = h.loc[d_idx, "year"].values
n_days = len(d_idx)
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)
cats = sorted(n_in["category"].unique())

cols = {
    "date": dates, "year": years,
    "dow": pd.to_datetime(dates).dayofweek,
    "dom": pd.to_datetime(dates).day,
    "month": pd.to_datetime(dates).month,
    "open": h["open"].values[d_idx],
    "close": h["close"].values[d_idx + 11],
    "rday": h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0,
    "r08": h["ret"].values[d_idx],
    "r09_19": h["close"].values[d_idx + 11] / h["open"].values[d_idx + 1] - 1.0,
}
for j in range(12):
    cols[f"r{j}"] = h["ret"].values[d_idx + j]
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
df["r_prev"] = df["rday"].shift(1)
df["r_prev2"] = df["rday"].shift(2)
df["r_prev3"] = df["rday"].shift(3)

print("=== 1. NEWS-ONLY LIGHTGBM CHECK (train 2021-24 -> val 2025-26) ===")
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
va_df = pd.DataFrame({"ts": h["timestamp"].values[va], "y": y12[va], "p": pv, "hr": h["hour"].values[va]})
va_df["q"] = pd.to_datetime(va_df["ts"]).dt.to_period("Q").astype(str)
print("  By quarter:", {q: round(np.corrcoef(g["p"], g["y"])[0,1], 3) for q, g in va_df.groupby("q")})
print("  By hour==8:", round(np.corrcoef(va_df.loc[va_df.hr==8,"p"], va_df.loc[va_df.hr==8,"y"])[0,1], 3))
print("  By hour!=8:", round(np.corrcoef(va_df.loc[va_df.hr!=8,"p"], va_df.loc[va_df.hr!=8,"y"])[0,1], 3))
# Also check exact simple feature correlations with y12 in 2025-26 (and on ALL 2021-26!)
print("  Simple corr of top LGBM features with y12 (2021-24 | 2025-26):")
for col in pd.Series(ml.feature_importances_, index=Xl.columns).sort_values(ascending=False).head(10).index:
    c1 = np.corrcoef(Xl.loc[tr, col], y12[tr])[0, 1]
    c2 = np.corrcoef(Xl.loc[va, col], y12[va])[0, 1]
    print(f"    {col:26s}: 21-24={c1:+.4f}  25-26={c2:+.4f}")

print("\n=== 2. 2025-2026 HOURLY AC, DAILY AC, VARIANCE RATIO, AND HOUR-BY-HOUR ===")
g21 = df[(df["year"] >= 2021) & (df["year"] <= 2024)].copy()
g25 = df[df["year"] >= 2025].copy()
r25 = h[h["year"] >= 2025]["ret"].values
l25 = np.log(h[h["year"] >= 2025]["close"] / h[h["year"] >= 2025]["open"]).values
ac_hits = []
for l in range(1, 49):
    rho = np.corrcoef(r25[:-l], r25[l:])[0, 1]
    t = rho * np.sqrt(len(r25) - l)
    if abs(t) > 1.9 or l <= 12:
        ac_hits.append(f"L{l}:{rho:+.3f}({t:+.1f})")
print("2025-26 Hourly AC:", " ".join(ac_hits))
vrs = []
for k in [2, 3, 6, 12, 24, 36, 60, 120, 240]:
    kr = np.array([l25[i:i+k].sum() for i in range(len(l25)-k+1)])
    vr = np.var(kr, ddof=1) / (k * np.var(l25, ddof=1))
    vrs.append(f"k={k}:{vr:.3f}")
print("2025-26 VR:", " ".join(vrs))
dr25 = g25["rday"].values
print("2025-26 Daily AC:", " ".join(f"L{l}:{np.corrcoef(dr25[:-l], dr25[l:])[0,1]:+.3f}({np.corrcoef(dr25[:-l], dr25[l:])[0,1]*np.sqrt(len(dr25)-l):+.1f})" for l in [1,2,3,4,5,6,7,8,9,10,12,15,20]))
R25 = g25[[f"r{j}" for j in range(12)]].values
print("2025-26 h=08 vs prev h=19:", round(np.corrcoef(R25[:-1, 11], R25[1:, 0])[0, 1], 4))
print("2021-24 h=08 vs prev h=19:", round(np.corrcoef(g21["r11"].values[:-1], g21["r0"].values[1:])[0, 1], 4))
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

print("\n=== 3. CHECK 2025-2026: DID `news.csv` CHANGE AT ALL vs 2021-2024? ===")
for lbl, m in [("2021-24", (n_in["year"]>=2021)&(n_in["year"]<=2024)), ("2025-26", n_in["year"]>=2025)]:
    sub = n_in[m]
    nd = 1043 if lbl=="2021-24" else 515
    print(f"  {lbl}: news/day={len(sub)/nd:.2f}, str_mean={sub['strength'].mean():.4f}, str_std={sub['strength'].std():.4f}, min_mean={sub['timestamp'].dt.minute.mean():.2f}")
    for c in ["INVENTORIES","MACRO","PRODUCTION","ENERGY_COSTS"]:
        sc = sub[sub["category"]==c]
        print(f"    {c:13s}: /d={len(sc)/nd:.3f} pos={sc['pos'].mean():.3f} str={sc['strength'].mean():.3f} "
              f"aft={((sc['window']=='after_close').sum()/nd):.3f} pre={((sc['window']=='pre_open').sum()/nd):.3f} int={((sc['window']=='intraday').sum()/nd):.3f}")

print("\n=== 4. CHECK 2025-2026: *IS* `2025-2026` A *DIFFERENT* HIDDEN SIGNAL (E.G. INTRADAY NEWS, SPREAD, VOL, PRICE LEVEL, OR 2025-ONLY LGBM)? ===")
# Check intraday news -> same-bar or next-bar return in 2021-24 AND 2025-26!
print("Intraday news (tradable at 09..19) -> r[0], r[1], r[0..2], r[0..5] (signed bps, t):")
for lbl, m_yr in [("2021-24", (n_in["year"]>=2021)&(n_in["year"]<=2024)), ("2025-26", n_in["year"]>=2025)]:
    print(f"  --- {lbl} ---")
    for c in cats:
        sub = n_in[m_yr & (n_in["category"]==c) & (n_in["window"]=="intraday")]
        idx = sub["t_idx"].values
        sgn = sub["sgn"].values
        parts = []
        for k in [1, 2, 3, 6, 12]:
            ok = idx + k - 1 < len(h)
            r = (h["close"].values[idx[ok]+k-1] / h["open"].values[idx[ok]] - 1.0) * sgn[ok]
            parts.append(f"f{k}:{r.mean()*1e4:+.1f}({r.mean()/r.std()*np.sqrt(len(r)):+.1f})")
        print(f"    {c:18s} n={len(sub):4d}: " + " ".join(parts))

print("\n=== 5. CHECK `2021-2024` `after_close` & `pre_open` & `intraday` FOR *OTHER 5* CATEGORIES TOO ===")
for lbl, m_yr in [("2021-24", (n_in["year"]>=2021)&(n_in["year"]<=2024)), ("2025-26", n_in["year"]>=2025)]:
    print(f"  --- {lbl} (pre_open + after_close -> r08, rday) ---")
    for c in cats:
        for w in ["after_close", "pre_open"]:
            sub = n_in[m_yr & (n_in["category"]==c) & (n_in["window"]==w)]
            if len(sub) < 50: continue
            idx = sub["t_idx"].values
            sgn = sub["sgn"].values
            r1 = (h["close"].values[idx] / h["open"].values[idx] - 1.0) * sgn
            ok = idx + 11 < len(h)
            r12 = (h["close"].values[idx[ok]+11] / h["open"].values[idx[ok]] - 1.0) * sgn[ok]
            print(f"    {c:18s} {w:11s} n={len(sub):4d}: r08={r1.mean()*1e4:+.1f}({r1.mean()/r1.std()*np.sqrt(len(r1)):+.1f}) rday={r12.mean()*1e4:+.1f}({r12.mean()/r12.std()*np.sqrt(len(r12)):+.1f})")

print("\n=== 6. CHECK *ALL 6 YEARS* PRICE LEVEL / OU / VOLATILITY / MEAN REVERSION! ===")
# Check if price is mean-reverting to a constant (~2150?) or moving mean!
p = df["open"].values
dp = df["rday"].values
for lbl, sl in [("ALL", slice(None)), ("2021-24", slice(8, 1051)), ("2025-26", slice(1051, None))]:
    ps = p[sl]
    rs = dp[sl]
    # AR(1) on price level: p_{t+1} - p_t = a + b * p_t
    X = np.column_stack([np.ones(len(ps)-1), ps[:-1]])
    y = np.diff(ps)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ b
    se = np.sqrt(np.diag(np.sum(res**2)/(len(y)-2) * np.linalg.inv(X.T @ X)))
    t = b / se
    half_life = -np.log(2) / np.log(1 + b[1]) if -1 < b[1] < 0 else np.inf
    eq = -b[0] / b[1] if abs(b[1]) > 1e-8 else np.nan
    # corr of price with next 1d, 5d, 10d, 20d return
    corrs = []
    for k in [1, 5, 10, 20, 40]:
        fw = ps[k:] / ps[:-k] - 1
        r = np.corrcoef(ps[:-k], fw)[0, 1]
        corrs.append(f"{k}d:{r:+.3f}({r*np.sqrt(len(fw)):+.1f})")
    print(f"  {lbl:8s}: b={b[1]:+.5f}(t={t[1]:+.2f}) eq={eq:.0f} HL={half_life:.1f}d | " + " ".join(corrs))

print("\n=== 7. CHECK *EXACT* `2025-2026` *NONLINEAR* SIGNALS: LGBM CV INSIDE 2025-2026 (train 2025 -> val 2026, & rev) ===")
# Build rich hourly + daily + news + calendar features
feat_d = {}
for c in cats:
    for w in ["aft","pre","int"]:
        for s in ["p","n","s","c"]:
            feat_d[f"{c[:3]}_{w}_{s}"] = df[f"{c[:3]}_{w}_{s}"]
for k in [1,2,3,5,10,20]:
    feat_d[f"rp_{k}"] = df["rday"].shift(1).rolling(k).sum()
    feat_d[f"vol_{k}"] = df["rday"].shift(1).rolling(k).std()
feat_d["open"] = df["open"]
feat_d["dow"] = df["dow"]
feat_d["dom"] = df["dom"]
feat_d["month"] = df["month"]
Xd = pd.DataFrame(feat_d)
yd = df["rday"].values
for name, tr_m, va_m in [
    ("2025->2026", df["year"].values==2025, df["year"].values==2026),
    ("2026->2025", df["year"].values==2026, df["year"].values==2025),
    ("2021-23->2024", (df["year"].values>=2021)&(df["year"].values<=2023), df["year"].values==2024),
]:
    m = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.03, num_leaves=7, min_child_samples=20,
                          subsample=0.8, colsample_bytree=0.5, reg_alpha=0.1, reg_lambda=2.0, random_state=42, verbose=-1)
    ok_tr = tr_m & np.isfinite(Xd["rp_20"].values)
    m.fit(Xd[ok_tr], yd[ok_tr])
    pr = m.predict(Xd[va_m])
    print(f"  Daily LGBM {name:14s}: corr={np.corrcoef(pr, yd[va_m])[0,1]:+.4f} top={dict(pd.Series(m.feature_importances_, index=Xd.columns).sort_values(ascending=False).head(6))}")

print("\n=== 8. CHECK *2025-2026* EXACT `vol` / `dstd` & `hstd` & `spread` & `volume` TIME SERIES ===")
df["hstd"] = h.groupby("date")["ret"].std().reindex(dates).values * 1e4
df["dvol"] = h.groupby("date")["volume_lots"].sum().reindex(dates).values
df["dspr"] = h.groupby("date")["avg_spread_usd"].mean().reindex(dates).values
for yr in range(2021, 2027):
    g = df[df["year"] == yr]
    print(f"  {yr}: hstd={g['hstd'].mean():.1f} dstd={g['rday'].std()*1e4:.1f} dvol={g['dvol'].mean():.1f} dspr={g['dspr'].mean():.3f} p=[{g['open'].min():.0f},{g['open'].max():.0f}] "
          f"r_p_vol={np.corrcoef(g['open'], g['hstd'])[0,1]:+.2f} r_hstd_lag1={np.corrcoef(g['hstd'][:-1], g['hstd'][1:])[0,1]:+.2f}")

# Check exact `cp` & `I/M/P` in Dec 2024 - Jan 2025 day by day!
print("\n=== 9. CHECK `rday` & `cp/r2` & `news` DAY-BY-DAY 2024-12-01 .. 2025-02-28 (wait: 2024-12-22?) ===")
sub = df[(df["date"] >= pd.to_datetime("2024-12-01").date()) & (df["date"] <= pd.to_datetime("2025-01-31").date())]
for _, r in sub.iterrows():
    if abs(r["rday"]) > 0.015 or (r["I"]==0 or r["M"]==0 or r["P"]==0):
        R_row = np.array([r[f"r{j}"] for j in range(12)])
        cpr = (R_row.sum()**2 - (R_row**2).sum()) / (R_row**2).sum()
        print(f"  {r['date']} rday={r['rday']*1e4:+6.0f} cp/r2={cpr:+5.2f} I={r['I']} M={r['M']} P={r['P']} r0..3={[int(round(x*1e4)) for x in R_row[:4]]}")
