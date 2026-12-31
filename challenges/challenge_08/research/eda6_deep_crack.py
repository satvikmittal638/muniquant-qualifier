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
h["ym"] = h["timestamp"].dt.to_period("M").astype(str)
h["bar_idx"] = np.arange(len(h))
ts_to_idx = dict(zip(h["timestamp"], h["bar_idx"]))
n["t_idx"] = n["tradable_from_bar"].map(ts_to_idx)
n_in = n.dropna(subset=["t_idx"]).copy()
n_in["t_idx"] = n_in["t_idx"].astype(int)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)
n_in["pos"] = (n_in["sentiment"] == "positive").astype(float)
n_in["neg"] = (n_in["sentiment"] == "negative").astype(float)
n_in["val"] = n_in["sgn"] * n_in["strength"]

d_idx = h.index[h["hour"] == 8].values
dates = h.loc[d_idx, "date"].values
years = h.loc[d_idx, "year"].values
n_days = len(d_idx)
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)

# Build comprehensive daily table
cols = {
    "date": dates,
    "year": years,
    "ym": h.loc[d_idx, "ym"].values,
    "dow": pd.to_datetime(dates).dayofweek,
    "dom": pd.to_datetime(dates).day,
    "rday": h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0,
    "r08": h["ret"].values[d_idx],
    "r09_13": h["close"].values[d_idx + 5] / h["open"].values[d_idx + 1] - 1.0,
    "r14_19": h["close"].values[d_idx + 11] / h["open"].values[d_idx + 6] - 1.0,
    "r09_19": h["close"].values[d_idx + 11] / h["open"].values[d_idx + 1] - 1.0,
    "r_prev": np.insert((h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0)[:-1], 0, np.nan),
    "r_prev2": np.insert((h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0)[:-2], 0, [np.nan, np.nan]),
    "r_next": np.append((h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0)[1:], np.nan),
    "r_next2": np.append((h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0)[2:], [np.nan, np.nan]),
    "vol_day": h.groupby(h["date"])["volume_lots"].sum().reindex(dates).values,
    "spr_day": h.groupby(h["date"])["avg_spread_usd"].mean().reindex(dates).values,
}
for j in range(12):
    cols[f"r{j}"] = h["ret"].values[d_idx + j]
cats = sorted(n_in["category"].unique())
for c in cats:
    sub = n_in[n_in["category"] == c]
    for w in ["after_close", "pre_open", "intraday"]:
        sw = sub[sub["window"] == w]
        tag = f"{c[:3]}_{w[:3]}"
        cols[f"{tag}_p"] = sw.groupby("d")["pos"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{tag}_n"] = sw.groupby("d")["neg"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{tag}_c"] = cols[f"{tag}_p"] + cols[f"{tag}_n"]
        cols[f"{tag}_s"] = cols[f"{tag}_p"] - cols[f"{tag}_n"]
        cols[f"{tag}_ps"] = sw[sw["pos"]==1].groupby("d")["strength"].sum().reindex(range(n_days), fill_value=0).values
        cols[f"{tag}_ns"] = sw[sw["neg"]==1].groupby("d")["strength"].sum().reindex(range(n_days), fill_value=0).values
df = pd.DataFrame(cols)

print("=== 1. EXACT SAME-DAY HOURLY CORR MATRIX: 2021-2024 vs 2025-2026 ===")
for lbl, m in [("2021-2024", df["year"]<=2024), ("2025-2026", df["year"]>=2025)]:
    R = df.loc[m, [f"r{j}" for j in range(12)]].values
    C = np.corrcoef(R.T)
    off = C[np.triu_indices(12, k=1)]
    print(f"  {lbl}: mean off-diag corr={off.mean():+.4f} (min={off.min():+.3f}, max={off.max():+.3f}), std(rday)={df.loc[m,'rday'].std()*1e4:.1f} bps, sqrt(12)*mean(std_h)={np.sqrt(12)*R.std(axis=0).mean()*1e4:.1f} bps")
    # Also residualize out INV_pre_n, MAC_pre_n, PRO_aft_p, ENE_pre_n!
    X = df.loc[m, ["INV_pre_n","MAC_pre_n","PRO_aft_p","ENE_pre_n"]].values
    X = np.column_stack([np.ones(len(X)), X])
    B = np.linalg.lstsq(X, R, rcond=None)[0]
    Res = R - X @ B
    Cr = np.corrcoef(Res.T)
    offr = Cr[np.triu_indices(12, k=1)]
    print(f"  {lbl} (AFTER removing 4 news): mean off-diag corr={offr.mean():+.4f} (min={offr.min():+.3f}, max={offr.max():+.3f})")

print("\n=== 2. CHECK 2021-2024: EXACT INTERACTION / NONLINEARITY OF (INV_pre_n, MAC_pre_n, PRO_aft_p, ENE_pre_n) ===")
g21 = df[(df["year"] >= 2021) & (df["year"] <= 2024)].copy()
print("--- By exact count 0, 1, 2, >=3 of each of the 4 ---")
for col in ["INV_pre_n", "MAC_pre_n", "PRO_aft_p", "ENE_pre_n"]:
    grp = g21.groupby(g21[col].clip(upper=3)).agg(
        n=("rday","count"),
        r08=("r08", lambda x: x.mean()*1e4),
        r09_13=("r09_13", lambda x: x.mean()*1e4),
        r14_19=("r14_19", lambda x: x.mean()*1e4),
        rday=("rday", lambda x: x.mean()*1e4),
        sday=("rday", lambda x: x.std()*1e4),
    )
    print(f"\n{col} (2021-24):")
    print(grp.round(1).to_string())

print("\n--- By binary indicators (INV_pre_n>=1, MAC_pre_n>=1, PRO_aft_p>=1) (2021-24) ---")
g21["I"] = (g21["INV_pre_n"] >= 1).astype(int)
g21["M"] = (g21["MAC_pre_n"] >= 1).astype(int)
g21["P"] = (g21["PRO_aft_p"] >= 1).astype(int)
g21["E"] = (g21["ENE_pre_n"] >= 1).astype(int)
gp = g21.groupby(["I","M","P"]).agg(
    n=("rday","count"),
    r08=("r08", lambda x: x.mean()*1e4),
    r09_13=("r09_13", lambda x: x.mean()*1e4),
    r14_19=("r14_19", lambda x: x.mean()*1e4),
    rday=("rday", lambda x: x.mean()*1e4),
    sday=("rday", lambda x: x.std()*1e4),
    rnext=("r_next", lambda x: x.mean()*1e4),
)
print(gp.round(1).to_string())

print("\n--- SAME (I, M, P) TABLE FOR 2025-2026! ---")
g25 = df[df["year"] >= 2025].copy()
g25["I"] = (g25["INV_pre_n"] >= 1).astype(int)
g25["M"] = (g25["MAC_pre_n"] >= 1).astype(int)
g25["P"] = (g25["PRO_aft_p"] >= 1).astype(int)
gp25 = g25.groupby(["I","M","P"]).agg(
    n=("rday","count"),
    r08=("r08", lambda x: x.mean()*1e4),
    r09_13=("r09_13", lambda x: x.mean()*1e4),
    r14_19=("r14_19", lambda x: x.mean()*1e4),
    rday=("rday", lambda x: x.mean()*1e4),
    sday=("rday", lambda x: x.std()*1e4),
    rnext=("r_next", lambda x: x.mean()*1e4),
)
print(gp25.round(1).to_string())

print("\n=== 3. CHECK STRENGTH EFFECT OF INV_pre_n, MAC_pre_n, PRO_aft_p, ENE_pre_n (controlling for count!) ===")
for col_c, col_s in [("INV_pre_n","INV_pre_ns"), ("MAC_pre_n","MAC_pre_ns"), ("PRO_aft_p","PRO_aft_ps"), ("ENE_pre_n","ENE_pre_ns")]:
    m1 = (g21[col_c] == 1)
    r = np.corrcoef(g21.loc[m1, col_s], g21.loc[m1, "rday"])[0, 1]
    t = r * np.sqrt(m1.sum())
    print(f"  2021-24 {col_c}==1 (n={m1.sum()}): corr(strength, rday)={r:+.4f} (t={t:+.2f})")
    m1_25 = (g25[col_c] == 1)
    r25 = np.corrcoef(g25.loc[m1_25, col_s], g25.loc[m1_25, "rday"])[0, 1]
    t25 = r25 * np.sqrt(m1_25.sum())
    print(f"  2025-26 {col_c}==1 (n={m1_25.sum()}): corr(strength, rday)={r25:+.4f} (t={t25:+.2f})")

print("\n=== 4. CHECK *MISSING* HOUR-LEVEL EFFECT OF INV/MAC/PRO/ENE: DOES EXACT `timestamp` / `pub_hour` MATTER?! ===")
for cat, win, sent in [("INVENTORIES","pre_open","negative"), ("MACRO","pre_open","negative"), ("PRODUCTION","after_close","positive"), ("ENERGY_COSTS","pre_open","negative")]:
    sub = n_in[(n_in["category"]==cat)&(n_in["window"]==win)&(n_in["sentiment"]==sent)].copy()
    sub["rday"] = df["rday"].values[sub["d"].values] * 1e4
    sub["ph"] = sub["timestamp"].dt.hour
    sub["yr"] = sub["timestamp"].dt.year
    print(f"  {cat} {win} {sent} by pub_hour (2021-24):")
    s21 = sub[sub["yr"]<=2024]
    print("   ", s21.groupby("ph")["rday"].agg(["count","mean"]).round(1).to_dict()["mean"])

print("\n=== 5. HUGE CHECK: EXACT BREAKPOINT! MONTH-BY-MONTH (2024-01 .. 2026-12) ===")
for ym, g in df[df["year"] >= 2024].groupby("ym"):
    # compute same-day off-diag corr, daily vol, momentum p6->r1, and OLS score!
    R = g[[f"r{j}" for j in range(12)]].values
    C = np.corrcoef(R.T)
    off = C[np.triu_indices(12, k=1)].mean()
    # score using 2021-24 signs
    sc = -g["INV_pre_n"] + g["MAC_pre_n"] + g["PRO_aft_p"]
    c_sc = np.corrcoef(sc, g["rday"])[0, 1] if sc.std() > 0 else 0
    # hourly mom
    gh = h[h["ym"] == ym]["ret"].values
    p6 = pd.Series(gh).rolling(6).sum().shift(1).values
    ok = np.isfinite(p6)
    cmom = np.corrcoef(p6[ok], gh[ok])[0, 1]
    c_i = np.corrcoef(g["INV_pre_n"], g["rday"])[0, 1] if g["INV_pre_n"].std()>0 else 0
    c_m = np.corrcoef(g["MAC_pre_n"], g["rday"])[0, 1] if g["MAC_pre_n"].std()>0 else 0
    c_p = np.corrcoef(g["PRO_aft_p"], g["rday"])[0, 1] if g["PRO_aft_p"].std()>0 else 0
    print(f"  {ym} n={len(g):2d} hstd={gh.std()*1e4:4.1f} dstd={g['rday'].std()*1e4:5.1f} offC={off:+.3f} mom={cmom:+.3f} sc={c_sc:+.3f} I={c_i:+.2f} M={c_m:+.2f} P={c_p:+.2f}")

print("\n=== 6. CHECK *LAGGED* 2021-24 NEWS -> NEXT-DAY / DAY+2 RETURNS! AND CHECK r_prev -> rday IN 2021-24 vs 2025-26 ===")
for lbl, g in [("2021-2024", g21), ("2025-2026", g25)]:
    ok = g[["r_prev","r_prev2","rday"]].notna().all(axis=1)
    gg = g[ok]
    print(f"  {lbl}: corr(r_prev, rday)={np.corrcoef(gg['r_prev'], gg['rday'])[0,1]:+.4f} (t={np.corrcoef(gg['r_prev'], gg['rday'])[0,1]*np.sqrt(len(gg)):+.2f}) | "
          f"corr(r_prev2, rday)={np.corrcoef(gg['r_prev2'], gg['rday'])[0,1]:+.4f} (t={np.corrcoef(gg['r_prev2'], gg['rday'])[0,1]*np.sqrt(len(gg)):+.2f})")
    # Check corr of (INV_pre_n, MAC_pre_n, PRO_aft_p) at day t with rday at t+k for k=-2..3!
    for col in ["INV_pre_n", "MAC_pre_n", "PRO_aft_p", "ENE_pre_n"]:
        row = []
        for k in [-2, -1, 0, 1, 2, 3]:
            y = g["rday"].shift(-k)
            m = y.notna()
            r = np.corrcoef(g.loc[m, col], y[m])[0, 1]
            row.append(f"t{k:+d}:{r:+.3f}")
        print(f"    {col:10s}: " + " ".join(row))

print("\n=== 7. CHECK *ALL* DAY-LEVEL NEWS & PRICE PREDICTORS IN 2025-2026! (|t| > 2.2) ===")
hits = []
feat_cols = [c for c in df.columns if c.endswith(("_p","_n","_c","_s")) or c in ["dow","dom","r_prev","r_prev2","vol_day","spr_day"]]
# add lagged r_prev and news lags!
g25f = df[df["year"] >= 2025].copy()
for col in feat_cols:
    x = g25f[col].values
    ok = np.isfinite(x)
    if np.std(x[ok]) == 0: continue
    for tgt in ["r08","r09_13","r14_19","rday","r_next"]:
        y = g25f[tgt].values
        ok2 = ok & np.isfinite(y)
        r = np.corrcoef(x[ok2], y[ok2])[0, 1]
        t = r * np.sqrt(ok2.sum())
        if abs(t) > 2.4:
            hits.append((abs(t), col, tgt, r, t))
print(f"  2025-2026 top correlations (out of {len(feat_cols)*5} tests):")
for _, col, tgt, r, t in sorted(hits, reverse=True)[:30]:
    print(f"    {col:14s} -> {tgt:7s}: r={r:+.4f} (t={t:+.2f})")

print("\n=== 8. CHECK *2021-2024* ALL DAY-LEVEL PREDICTORS (incl. OTHER 5 & INTRADAY!) ===")
hits21 = []
for col in feat_cols:
    x = g21[col].values
    ok = np.isfinite(x)
    if np.std(x[ok]) == 0: continue
    for tgt in ["r08","r09_13","r14_19","rday","r_next"]:
        y = g21[tgt].values
        ok2 = ok & np.isfinite(y)
        r = np.corrcoef(x[ok2], y[ok2])[0, 1]
        t = r * np.sqrt(ok2.sum())
        if abs(t) > 2.8:
            hits21.append((abs(t), col, tgt, r, t))
print(f"  2021-2024 top correlations |t|>2.8:")
for _, col, tgt, r, t in sorted(hits21, reverse=True)[:30]:
    print(f"    {col:14s} -> {tgt:7s}: r={r:+.4f} (t={t:+.2f})")

print("\n=== 9. CHECK IF *TODAY's* rday (2021-24 vs 2025-26) CORRELATES WITH PRICE *LEVEL* OR *PAST N-DAY RET* ===")
for lbl, g in [("2021-24", g21), ("2025-26", g25)]:
    p_open = h["open"].values[d_idx[g.index]]
    row = [f"p:{np.corrcoef(p_open, g['rday'])[0,1]:+.3f}"]
    for k in [1,2,3,5,10,20]:
        rp = pd.Series(df["rday"].values).shift(1).rolling(k).sum().values[g.index]
        ok = np.isfinite(rp)
        r = np.corrcoef(rp[ok], g["rday"].values[ok])[0,1]
        row.append(f"p{k}d:{r:+.3f}({r*np.sqrt(ok.sum()):+.1f})")
    print(f"  {lbl}: " + " ".join(row))
    # Also check weekday, day-of-month, hour mean returns!
    print(f"  {lbl} hour means (bps): " + " ".join(f"{8+j:02d}:{g[f'r{j}'].mean()*1e4:+.1f}" for j in range(12)))
    print(f"  {lbl} dow means (bps):  " + " ".join(f"{d}:{g[g['dow']==d]['rday'].mean()*1e4:+.1f}" for d in range(5)))
