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
h["hy"] = h["year"].astype(str) + np.where(h["timestamp"].dt.month <= 6, "H1", "H2")
h["qtr"] = h["year"].astype(str) + "Q" + ((h["timestamp"].dt.month - 1) // 3 + 1).astype(str)
h["bar_idx"] = np.arange(len(h))
ts_to_idx = dict(zip(h["timestamp"], h["bar_idx"]))
n["t_idx"] = n["tradable_from_bar"].map(ts_to_idx)
n_in = n.dropna(subset=["t_idx"]).copy()
n_in["t_idx"] = n_in["t_idx"].astype(int)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)
n_in["pos"] = (n_in["sentiment"] == "positive").astype(float)
n_in["neg"] = (n_in["sentiment"] == "negative").astype(float)

d_idx = h.index[h["hour"] == 8].values
dates = h.loc[d_idx, "date"].values
n_days = len(d_idx)
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)

cols = {
    "date": dates,
    "year": h.loc[d_idx, "year"].values,
    "hy": h.loc[d_idx, "hy"].values,
    "qtr": h.loc[d_idx, "qtr"].values,
    "dow": pd.to_datetime(dates).dayofweek,
    "open": h["open"].values[d_idx],
    "high": h["high"].values.reshape(-1, 12).max(axis=1),
    "low": h["low"].values.reshape(-1, 12).min(axis=1),
    "close": h["close"].values[d_idx + 11],
}
for j in range(12):
    cols[f"r{j}"] = h["ret"].values[d_idx + j]
df = pd.DataFrame(cols)
df["rday"] = df["close"] / df["open"] - 1.0
df["rmorn"] = h["close"].values[d_idx + 5] / h["open"].values[d_idx] - 1.0
df["raft"] = h["close"].values[d_idx + 11] / h["open"].values[d_idx + 6] - 1.0
df["ibs"] = (df["close"] - df["low"]) / (df["high"] - df["low"])
df["r_prev"] = df["rday"].shift(1)
df["r_prev2"] = df["rday"].shift(2)
df["r_prev3"] = df["rday"].shift(3)
df["r19_prev"] = df["r11"].shift(1)
df["ibs_prev"] = df["ibs"].shift(1)

print("=== 1. VERIFY ALL CLAIMS IN ATTACHED TEXT (12 HALF-YEARS) ===")
print(f"{'HY':6s} {'n':3s} {'m>a':6s} {'r_d2>d':7s} {'r_d1>d':7s} {'19>08':7s} {'17>19':7s} {'17>18':7s} {'18>19':7s} {'r_d2>r09_19':11s} {'r_d2>r14_19':11s} {'p>fut24':8s} {'r_d2->r0':8s}")
for hy, g in df.groupby("hy"):
    if len(g) < 50: continue
    def cr(a, b):
        m = g[[a, b]].notna().all(axis=1)
        return np.corrcoef(g.loc[m, a], g.loc[m, b])[0, 1]
    r09_19 = (h["close"].values[d_idx + 11] / h["open"].values[d_idx + 1] - 1.0)
    g = g.copy()
    g["r09_19"] = r09_19[g.index]
    g["r14_19"] = g["raft"]
    g["p_next2"] = (df["close"].shift(-2) / df["close"] - 1.0).loc[g.index]
    print(f"{hy:6s} {len(g):3d} {cr('rmorn','raft'):+6.3f} {cr('r_prev2','rday'):+7.3f} {cr('r_prev','rday'):+7.3f} "
          f"{cr('r19_prev','r0'):+7.3f} {cr('r9','r11'):+7.3f} {cr('r9','r10'):+7.3f} {cr('r10','r11'):+7.3f} "
          f"{cr('r_prev2','r09_19'):+11.3f} {cr('r_prev2','r14_19'):+11.3f} {cr('open','p_next2'):+8.3f} {cr('r_prev2','r0'):+8.3f}")

print("\n=== 2. EXACT HOURLY PROFILE OF `ret[d-2] -> day d` AND `ret[d-1] -> day d` (2021-24 vs 2025-26) ===")
for lbl, m in [("2021-24", (df["year"]>=2021)&(df["year"]<=2024)), ("2025-26", df["year"]>=2025), ("ALL", df["year"]>=2021)]:
    g = df[m].dropna(subset=["r_prev","r_prev2"])
    p2 = [np.corrcoef(g["r_prev2"], g[f"r{j}"])[0, 1] for j in range(12)]
    p1 = [np.corrcoef(g["r_prev"], g[f"r{j}"])[0, 1] for j in range(12)]
    p3 = [np.corrcoef(g["r_prev3"].fillna(0), g[f"r{j}"])[0, 1] for j in range(12)]
    print(f"  {lbl:8s} r_prev2->r_h: " + " ".join(f"{8+j:02d}:{v:+.3f}" for j, v in enumerate(p2)))
    print(f"  {lbl:8s} r_prev1->r_h: " + " ".join(f"{8+j:02d}:{v:+.3f}" for j, v in enumerate(p1)))
    print(f"  {lbl:8s} r_prev3->r_h: " + " ".join(f"{8+j:02d}:{v:+.3f}" for j, v in enumerate(p3)))
    # Also which HOUR of day d-2 drives day d?!
    d2_h = [np.corrcoef(df[f"r{j}"].shift(2).loc[g.index], g["rday"])[0, 1] for j in range(12)]
    d1_h = [np.corrcoef(df[f"r{j}"].shift(1).loc[g.index], g["rday"])[0, 1] for j in range(12)]
    print(f"  {lbl:8s} r_h[d-2]->rd: " + " ".join(f"{8+j:02d}:{v:+.3f}" for j, v in enumerate(d2_h)))
    print(f"  {lbl:8s} r_h[d-1]->rd: " + " ".join(f"{8+j:02d}:{v:+.3f}" for j, v in enumerate(d1_h)))

print("\n=== 3. CHECK ALL 66 SAME-DAY & 144 NEXT-DAY & 144 DAY+2 HOUR PAIRS ACROSS BOTH ERAS ===")
g21 = df[(df["year"]>=2021)&(df["year"]<=2024)].copy()
g25 = df[df["year"]>=2025].copy()
R21 = g21[[f"r{j}" for j in range(12)]].values
R25 = g25[[f"r{j}" for j in range(12)]].values
print("Pairs with SAME sign and |t21|>2 AND |t25|>2 (across lag 0, 1, 2 days):")
for lag in [0, 1, 2]:
    for i in range(12):
        for j in range(12):
            if lag == 0 and j <= i: continue
            c21 = np.corrcoef(R21[:-lag or None, i], R21[lag:, j])[0, 1]
            c25 = np.corrcoef(R25[:-lag or None, i], R25[lag:, j])[0, 1]
            t21 = c21 * np.sqrt(len(R21) - lag)
            t25 = c25 * np.sqrt(len(R25) - lag)
            if c21 * c25 > 0 and abs(t21) > 2.0 and abs(t25) > 2.0:
                print(f"  lag={lag}d h{8+i:02d}->h{8+j:02d}: 21-24={c21:+.3f}(t={t21:+.2f})  25-26={c25:+.3f}(t={t25:+.2f})")

print("\n=== 4. CHECK *EXACT* `ret[d-2]` NONLINEARITY (quintiles & deciles & 2021-24 vs 2025-26) ===")
for lbl, g in [("2021-24", g21), ("2025-26", g25), ("ALL", df[df["year"]>=2021])]:
    gg = g.dropna(subset=["r_prev2"]).copy()
    gg["bin"] = pd.qcut(gg["r_prev2"], 6, labels=False)
    print(f"  {lbl} r_prev2 sextiles -> rday (bps):")
    print(gg.groupby("bin").agg(n=("rday","count"), rp2_m=("r_prev2", lambda x: x.mean()*1e4), rd_m=("rday", lambda x: x.mean()*1e4), rd_t=("rday", lambda x: x.mean()/x.std()*np.sqrt(len(x)))).round(1).to_string())

print("\n=== 5. CHECK `19:00 -> 08:00` NONLINEARITY AND COSTS ===")
for lbl, g in [("2021-24", g21), ("2025-26", g25), ("ALL", df[df["year"]>=2021])]:
    gg = g.dropna(subset=["r19_prev"]).copy()
    print(f"  {lbl} r19_prev bins -> r0 (bps):")
    bins = [-1, -0.006, -0.004, -0.002, 0.0, 0.002, 0.004, 0.006, 1]
    gg["b"] = pd.cut(gg["r19_prev"], bins)
    print(gg.groupby("b", observed=False).agg(n=("r0","count"), r19=("r19_prev", lambda x: x.mean()*1e4), r0=("r0", lambda x: x.mean()*1e4), sd=("r0", lambda x: x.std()*1e4), t=("r0", lambda x: x.mean()/x.std()*np.sqrt(len(x)) if len(x)>2 else 0)).round(1).to_string())

print("\n=== 6. CHECK `VOLUME / SPREAD` SIGNAL (TRUE NEWS-ADJUSTED LIQUIDITY!) ===")
bar_cnt = n_in.groupby("t_idx").size().reindex(range(len(h)), fill_value=0).values
h["has_news"] = (bar_cnt > 0).astype(int)
h["n_cnt"] = bar_cnt
h["vol_resid"] = h["volume_lots"] - h.groupby(["hour","has_news"])["volume_lots"].transform("mean")
h["spr_resid"] = h["avg_spread_usd"] - h.groupby(["hour","has_news"])["avg_spread_usd"].transform("mean")
print("Check volume_lots mean by (hour, has_news):")
print(h.pivot_table(index="hour", columns="has_news", values="volume_lots", aggfunc="mean").round(1).to_string())
print("Check avg_spread_usd mean by (hour, has_news):")
print(h.pivot_table(index="hour", columns="has_news", values="avg_spread_usd", aggfunc="mean").round(2).to_string())
print("Check abs(ret)*1e4 mean by (hour, has_news):")
h["aret"] = h["ret"].abs() * 1e4
print(h.pivot_table(index="hour", columns="has_news", values="aret", aggfunc="mean").round(1).to_string())
print("Check corr(has_news, volume_lots) within EACH hour (2021-24 vs 2025-26):")
for hr in range(8, 20):
    m1 = (h["hour"]==hr) & (h["year"]<=2024)
    m2 = (h["hour"]==hr) & (h["year"]>=2025)
    c1 = np.corrcoef(h.loc[m1,"has_news"], h.loc[m1,"volume_lots"])[0,1] if h.loc[m1,"has_news"].std()>0 else 0
    c2 = np.corrcoef(h.loc[m2,"has_news"], h.loc[m2,"volume_lots"])[0,1] if h.loc[m2,"has_news"].std()>0 else 0
    print(f"  h={hr:02d}: 21-24={c1:+.3f} 25-26={c2:+.3f}")
# Check if vol_resid / spr_resid / has_news predict NEXT returns!
for col in ["has_news", "vol_resid", "spr_resid"]:
    for fh in [1, 3, 6, 12]:
        fwd = (pd.Series(h["close"].values).shift(-fh) / h["close"] - 1.0).values
        for lbl, m in [("21-24", h["year"]<=2024), ("25-26", h["year"]>=2025)]:
            ok = m.values & np.isfinite(fwd)
            r = np.corrcoef(h[col].values[ok], fwd[ok])[0, 1]
            t = r * np.sqrt(ok.sum())
            if abs(t) > 2.0:
                print(f"  {lbl} {col:10s} -> f{fh:2d}: r={r:+.4f} (t={t:+.2f})")

print("\n=== 7. CHECK `volume_lots`, `avg_spread_usd` vs `abs(ret)` AND `range` (IS `volume_lots` INFORMATIVE OF DRIFT OR NOISE?) ===")
h["range_pct"] = (h["high"] - h["low"]) / h["open"]
h["ret_sq"] = h["ret"] ** 2
for lbl, m in [("21-24", h["year"]<=2024), ("25-26", h["year"]>=2025)]:
    sub = h[m & (h["hour"]!=8)]
    print(f"  {lbl}: corr(vol_resid, aret)={np.corrcoef(sub.vol_resid, sub.aret)[0,1]:+.3f}, corr(spr_resid, aret)={np.corrcoef(sub.spr_resid, sub.aret)[0,1]:+.3f}, corr(vol_resid, spr_resid)={np.corrcoef(sub.vol_resid, sub.spr_resid)[0,1]:+.3f}")
    # check signed_vol_resid predicting next return
    sv = np.sign(sub["ret"].values) * sub["vol_resid"].values
    nr1 = h["ret"].shift(-1).loc[sub.index].values
    ok = np.isfinite(nr1)
    print(f"  {lbl}: corr(sign*vol_resid, next_r1)={np.corrcoef(sv[ok], nr1[ok])[0,1]:+.4f} | corr(ret*has_news, next_r1)={np.corrcoef((sub.ret*sub.has_news).values[ok], nr1[ok])[0,1]:+.4f} vs no_news={np.corrcoef((sub.ret*(1-sub.has_news)).values[ok], nr1[ok])[0,1]:+.4f}")

print("\n=== 8. CHECK `rday[d-2]` * `rday[d]` BY `rday[d]` BEING 111 vs not111 IN 2021-24, AND BY `vol` IN 2025-26 ===")
g21["not111"] = ~((df.loc[g21.index,"rday"] > 999))  # placeholder
# Also check exact lagged ACF of DAILY returns from lag 1 to 30, separately for 2021-24 and 2025-26, AND check if `r_d - E[r_d|news]` changes lag-2!
n_08 = n_in[n_in["t_idx"].isin(d_idx)].copy()
n_08["d"] = n_08["t_idx"].map(idx_to_day)
for c, w, s, col in [("INVENTORIES","pre_open","negative","I"), ("MACRO","pre_open","negative","M"), ("PRODUCTION","after_close","positive","P")]:
    sw = n_08[(n_08["category"]==c)&(n_08["window"]==w)&(n_08["sentiment"]==s)]
    df[col] = (sw.groupby("d").size().reindex(range(n_days), fill_value=0).values >= 1).astype(int)
for lbl, m in [("2021-24", (df["year"]>=2021)&(df["year"]<=2024)), ("2025-26", df["year"]>=2025)]:
    g = df[m].copy()
    print(f"\n  {lbl} Daily AC lags 1..15 (raw):")
    rd = g["rday"].values
    print("   ", " ".join(f"L{l}:{np.corrcoef(rd[:-l], rd[l:])[0,1]:+.3f}({np.corrcoef(rd[:-l], rd[l:])[0,1]*np.sqrt(len(rd)-l):+.1f})" for l in range(1, 16)))
    # Residualize out I, M, P
    X = np.column_stack([np.ones(len(g)), g[["I","M","P"]].values])
    res = rd - X @ np.linalg.lstsq(X, rd, rcond=None)[0]
    print(f"  {lbl} Daily AC lags 1..15 (resid I,M,P):")
    print("   ", " ".join(f"L{l}:{np.corrcoef(res[:-l], res[l:])[0,1]:+.3f}({np.corrcoef(res[:-l], res[l:])[0,1]*np.sqrt(len(res)-l):+.1f})" for l in range(1, 16)))
    # Also check by weekday: Mon..Fri -> does lag-2 work across weekends identically?
    print(f"  {lbl} r_prev2 -> rday by weekday:")
    gg = g.dropna(subset=["r_prev2"])
    print("   ", " ".join(f"d{dw}:{np.corrcoef(gg[gg.dow==dw].r_prev2, gg[gg.dow==dw].rday)[0,1]:+.3f}" for dw in range(5)))
    # Also check if close-to-close overnight-inclusive vs r09_19!
    print(f"  {lbl} r_prev2 -> r08: {np.corrcoef(gg.r_prev2, gg.r0)[0,1]:+.3f}, -> r09_19: {np.corrcoef(gg.r_prev2, (df.close.values/h.open.values[d_idx+1]-1)[gg.index])[0,1]:+.3f}")
    # Also check r_prev2 in 2021-24 for 111 vs not111
    if lbl == "2021-24":
        m111 = (gg.I==1)&(gg.M==1)&(gg.P==1)
        print(f"    21-24 111 (n={m111.sum()}): r_prev1={np.corrcoef(gg.loc[m111,'r_prev'], gg.loc[m111,'rday'])[0,1]:+.3f}, r_prev2={np.corrcoef(gg.loc[m111,'r_prev2'], gg.loc[m111,'rday'])[0,1]:+.3f}")
        print(f"    21-24 not111 (n={(~m111).sum()}): r_prev1={np.corrcoef(gg.loc[~m111,'r_prev'], gg.loc[~m111,'rday'])[0,1]:+.3f}, r_prev2={np.corrcoef(gg.loc[~m111,'r_prev2'], gg.loc[~m111,'rday'])[0,1]:+.3f}")
        # Check if r_prev2 is actually a 1-day-shifted effect or EXACTLY 2-day (24-bar)!
        print(f"    21-24 rday[t] ~ rday[t-1] + rday[t-2] + rday[t-3] + I + M + P:")
        gg2 = g.dropna(subset=["r_prev","r_prev2","r_prev3"])
        X2 = np.column_stack([np.ones(len(gg2)), gg2[["r_prev","r_prev2","r_prev3","I","M","P"]].values])
        y2 = gg2["rday"].values
        b2 = np.linalg.lstsq(X2, y2, rcond=None)[0]
        rs2 = y2 - X2 @ b2
        se2 = np.sqrt(np.diag(np.sum(rs2**2)/(len(y2)-X2.shape[1]) * np.linalg.inv(X2.T @ X2)))
        for name, bv, tv in zip(["const","r_p1","r_p2","r_p3","I","M","P"], b2, b2/se2):
            print(f"      {name:6s}: {bv:+.4f} (t={tv:+.2f})")
