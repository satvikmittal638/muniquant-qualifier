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
h["qtr"] = h["year"].astype(str) + "Q" + ((h["timestamp"].dt.month - 1) // 3 + 1).astype(str)
h["bar_idx"] = np.arange(len(h))
ts_to_idx = dict(zip(h["timestamp"], h["bar_idx"]))
n["t_idx"] = n["tradable_from_bar"].map(ts_to_idx)
n_in = n.dropna(subset=["t_idx"]).copy()
n_in["t_idx"] = n_in["t_idx"].astype(int)
n_in["pos"] = (n_in["sentiment"] == "positive").astype(float)
n_in["neg"] = (n_in["sentiment"] == "negative").astype(float)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)
n_in["val"] = n_in["sgn"] * n_in["strength"]

d_idx = h.index[h["hour"] == 8].values
dates = h.loc[d_idx, "date"].values
n_days = len(d_idx)
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)
cats = sorted(n_in["category"].unique())

cols = {
    "date": dates, "year": h.loc[d_idx, "year"].values,
    "qtr": h.loc[d_idx, "qtr"].values,
    "dow": pd.to_datetime(dates).dayofweek,
    "open": h["open"].values[d_idx], "close": h["close"].values[d_idx + 11],
    "rday": h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0,
}
for j in range(12):
    cols[f"r{j}"] = h["ret"].values[d_idx + j]
for c in cats:
    sub = n_in[n_in["category"] == c]
    for w in ["after_close","pre_open","intraday"]:
        sw = sub[sub["window"] == w]; t = f"{c[:3]}_{w[:3]}"
        cols[f"{t}_p"] = sw.groupby("d")["pos"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{t}_n"] = sw.groupby("d")["neg"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{t}_s"] = cols[f"{t}_p"] - cols[f"{t}_n"]
        cols[f"{t}_c"] = cols[f"{t}_p"] + cols[f"{t}_n"]
        cols[f"{t}_v"] = sw.groupby("d")["val"].sum().reindex(range(n_days), fill_value=0).values
df = pd.DataFrame(cols)
df["I"] = (df["INV_pre_n"] >= 1).astype(int)
df["M"] = (df["MAC_pre_n"] >= 1).astype(int)
df["P"] = (df["PRO_aft_p"] >= 1).astype(int)
df["bomb_m"] = ((df.year<=2024)&(df.dow==0)&(df.M==0)).astype(int)
df["bomb_w"] = ((df.year<=2024)&(df.dow==2)&(df.P==0)).astype(int)
df["bomb_f"] = ((df.year<=2024)&(df.dow==4)&(df.I==0)).astype(int)
g21_m = df.year.between(2021, 2024)
Xb = np.column_stack([np.ones(g21_m.sum()), df.loc[g21_m, ["bomb_m","bomb_w","bomb_f"]].values])
df["res_d"] = df["rday"].values
df.loc[g21_m, "res_d"] = df.loc[g21_m, "rday"].values - Xb @ np.linalg.lstsq(Xb, df.loc[g21_m, "rday"].values, rcond=None)[0]

print("=== 1. EXACT TEST: `FRI ENE_pre_s` (AND `ENE_pre_p`, `ENE_pre_n`) ACROSS 24 QUARTERS & ALL 3 SUBSETS ===")
gf = df[(df.year >= 2021) & (df.dow == 4)].copy()
for lbl, m in [("ALL FRI (res)", np.ones(len(gf), bool)),
               ("21-24 FRI I==1", (gf.year<=2024)&(gf.I==1)),
               ("21-24 FRI I==0", (gf.year<=2024)&(gf.I==0)),
               ("25-26 FRI", gf.year>=2025)]:
    g = gf[m]
    y = g["res_d"].values * 1e4 if "res" in lbl else g["rday"].values * 1e4
    for col in ["ENE_pre_s", "ENE_pre_p", "ENE_pre_n", "ENE_pre_v"]:
        x = g[col].values
        r, p = stats.pearsonr(x, y)
        slope = np.cov(x, y, ddof=1)[0,1] / np.var(x, ddof=1)
        print(f"  {lbl:15s} (n={len(g):3d}) {col:10s}: r={r:+.3f} p={p:.5f} slope={slope:+6.1f} bps")
    # Also exact trade: short when ENE_pre_s > 0, long when ENE_pre_s < 0, flat when 0!
    pos = -np.sign(g["ENE_pre_s"].values)
    tr = pos[pos != 0] * y[pos != 0]
    print(f"    -> binary sign(-ENE_pre_s): n={len(tr)} gross={tr.mean():+.1f} bps, t={tr.mean()/tr.std(ddof=1)*np.sqrt(len(tr)):+.2f}, hit={(tr>0).mean():.3f}")

# Check ALSO: `THU ENE_pre_s` and `MON/TUE/WED ENE_pre_s`!
print("\n=== 2. `ENE_pre_s` BINARY TRADE (`-sign(ENE_pre_s)`) BY WEEKDAY (ALL 2021-26, 2021-24 res, 2025-26!) ===")
for dw, nm in enumerate(["MON","TUE","WED","THU","FRI"]):
    for lbl, m in [("21-24", g21_m), ("25-26", df.year>=2025), ("ALL  ", df.year>=2021)]:
        g = df[m & (df.dow==dw)]
        y = g["res_d"].values * 1e4
        pos = -np.sign(g["ENE_pre_s"].values)
        tr = pos[pos != 0] * y[pos != 0]
        print(f"  {nm} {lbl}: n={len(tr):3d} gross={tr.mean():+6.1f} bps, t={tr.mean()/tr.std(ddof=1)*np.sqrt(len(tr)):+.2f}, hit={(tr>0).mean():.3f}")

print("\n=== 3. WAIT: CHECK *ALL* `FRI` NEWS FEATURES `ENE_pre` `ENE_aft` `ENE_int` — INCLUDING `pub_hour` & `strength` & `count`! ===")
# Check FRI ENE_pre by pub_hour (5, 6, 7)!
n_f = n_in[(n_in.category=="ENERGY_COSTS") & (n_in.window=="pre_open")].copy()
n_f["dow"] = df["dow"].values[n_f["d"].values]
n_f["year"] = df["year"].values[n_f["d"].values]
n_f["res_d"] = df["res_d"].values[n_f["d"].values] * 1e4
n_f["ph"] = n_f["timestamp"].dt.hour
n_f_fri = n_f[(n_f.dow==4) & (n_f.year>=2021)]
print("  FRI ENE_pre sgn*res_d by pub_hour:")
for ph, g in n_f_fri.groupby("ph"):
    v = -g["sgn"] * g["res_d"]
    print(f"    hour {ph}: n={len(g):3d} (-sgn*res_d)={v.mean():+6.1f} bps (t={v.mean()/v.std()*np.sqrt(len(v)):+.2f})")
# Check FRI ENE_pre count==1 by exact strength quintile (signed -sgn * res_d)!
n_f_fri = n_f_fri.copy()
n_f_fri["q"] = pd.qcut(n_f_fri["strength"], 5, labels=False)
n_f_fri["tr"] = -n_f_fri["sgn"] * n_f_fri["res_d"]
print("  FRI ENE_pre (-sgn*res_d) by strength quintile (ALL 21-26):")
print(n_f_fri.groupby("q").agg(n=("tr","count"), s_m=("strength","mean"), tr=("tr","mean"), t=("tr", lambda x: x.mean()/x.std()*np.sqrt(len(x)))).round(2).to_string())

# Check if FRI ENE_pre reverses at next day (MON)!
print("\n  Check FRI ENE_pre_s -> next day (MON) AND prev day (THU) AND FRI open..close:")
gf = df[(df.year >= 2021) & (df.dow == 4)].copy()
for k in [-2, -1, 0, 1, 2]:
    y = df["res_d"].shift(-k).loc[gf.index]
    m = y.notna()
    r = np.corrcoef(gf.loc[m, "ENE_pre_s"], y[m])[0, 1]
    t = r * np.sqrt(m.sum())
    print(f"    lag t{k:+d}: r={r:+.3f} (t={t:+.2f})")

print("\n=== 4. *WAIT A SECOND!!* CHECK `FRI` `ENE_pre_s` IN 2021-24 `res_d` BY *EXACT* `FRI` `08..19` RETURN — IS IT A *SPECIFIC* `pub_hour` OR *WHOLE DAY*?! ===")
# Also check `FRI` `ENE_pre` WITH `res_d` residualized on `r_d1` and `r_d2`!
gf_all = df[df.year >= 2021].copy()
gf_all["r_d1"] = gf_all["rday"].shift(1)
gf_all["r_d2"] = gf_all["rday"].shift(2)
# Check ALL 12 hours on FRI: 2021-24 AND 2025-26 AND ALL!
for lbl, m in [("2021-24", df.year.between(2021,2024)&(df.dow==4)), ("2025-26", (df.year>=2025)&(df.dow==4)), ("ALL    ", (df.year>=2021)&(df.dow==4))]:
    g = df[m]
    print(f"  {lbl} FRI corr(-ENE_pre_s, r_h): " + " ".join(f"{8+j:02d}:{np.corrcoef(-g.ENE_pre_s, g[f'r{j}'])[0,1]:+.2f}" for j in range(12)))
# Check FRI ENE_pre_s -> res_d on ALL 12 half-years (using -sign(ENE_pre_s) gross bps!)
print("  Half-yearly FRI (-sign(ENE_pre_s) * res_d bps):")
df["hy"] = df["year"].astype(str) + np.where(pd.to_datetime(df["date"]).dt.month <= 6, "H1", "H2")
for hy, g in df[(df.year>=2021)&(df.dow==4)].groupby("hy"):
    pos = -np.sign(g["ENE_pre_s"].values)
    tr = pos[pos!=0] * g["res_d"].values[pos!=0] * 1e4
    print(f"    {hy}: n={len(tr):2d} mean={tr.mean():+6.1f} bps hit={(tr>0).mean():.2f}")

print("\n=== 5. *CHECK* `ENERGY_COSTS` `after_close` & `intraday` ON ALL 5 WEEKDAYS (DID WE MISS A SECOND `ENE` EFFECT?!) ===")
for col in ["ENE_aft_s", "ENE_int_s", "ENE_aft_p", "ENE_aft_n", "ENE_int_p", "ENE_int_n"]:
    parts = []
    for dw, nm in enumerate(["M","T","W","R","F"]):
        g = df[(df.year>=2021)&(df.dow==dw)]
        r = np.corrcoef(g[col], g["res_d"])[0,1]
        parts.append(f"{nm}:{r:+.3f}({r*np.sqrt(len(g)):+.1f})")
    print(f"  {col:10s}: " + " ".join(parts))

print("\n=== 6. CHECK *ALL* `ENERGY_COSTS` + `INV` + `MAC` + `PRO` `COUNT DISTRIBUTION`! (WHY `ENE` = 3.5/day?) ===")
for c in ["ENERGY_COSTS", "INVENTORIES", "MACRO", "PRODUCTION"]:
    for w in ["after_close", "pre_open", "intraday"]:
        col = f"{c[:3]}_{w[:3]}_c"
        vc = df[col].value_counts().sort_index().to_dict()
        print(f"  {col:10s} (mean={df[col].mean():.3f}, var={df[col].var():.3f}): {vc}")
# Also check exact FRI vs MON-THU count of ENE_pre!
print("  ENE_pre_c MON-THU:", df[df.dow<4].ENE_pre_c.mean().round(3), "FRI:", df[df.dow==4].ENE_pre_c.mean().round(3))

print("\n=== 7. CHECK *EXACT* `FRI` `ENE_pre_s` *PLUS* `I, M, P` IN `2021-24`: IS `2021-24` `r_d1`, `r_d2` *STILL* THERE? CHECK `MON/TUE/WED/THU/FRI` `r_d2`! ===")
# Check if ENE_pre_s is correlated with I, M, P, r_d1, r_d2!
gf2 = df[(df.year>=2021)&(df.dow==4)].copy()
gf2["r_d1"] = df["rday"].shift(1).loc[gf2.index]
gf2["r_d2"] = df["rday"].shift(2).loc[gf2.index]
print("  FRI ENE_pre_s corr with I:", round(np.corrcoef(gf2.ENE_pre_s, gf2.I)[0,1],3),
      "r_d1:", round(np.corrcoef(gf2.ENE_pre_s, gf2.r_d1)[0,1],3),
      "r_d2:", round(np.corrcoef(gf2.ENE_pre_s, gf2.r_d2)[0,1],3))

print("\n=== 8. CHECK *2021-24* `MON`, `WED`, `FRI` `RESIDUAL` `offC` — WAIT: IS `FRI` `ENE_pre_s` THE *ONLY* REASON `2021-24 FRI I==1` HAD `offC = +0.015`?! ===")
g21_f1 = df[g21_m & (df.dow==4) & (df.I==1)].copy()
R = g21_f1[[f"r{j}" for j in range(12)]].values
print("  21-24 FRI I==1 raw offC:", round(np.corrcoef(R.T)[np.triu_indices(12,1)].mean(), 4))
X = np.column_stack([np.ones(len(g21_f1)), g21_f1["ENE_pre_s"].values])
Res = R - X @ np.linalg.lstsq(X, R, rcond=None)[0]
print("  21-24 FRI I==1 after ENE_pre_s offC:", round(np.corrcoef(Res.T)[np.triu_indices(12,1)].mean(), 4))
# Check 2021-24 ALL non-bomb days after removing FRI ENE_pre_s AND r_d1 AND r_d2!
g21_all = df[g21_m].copy()
g21_all["r_d1"] = df["rday"].shift(1).loc[g21_all.index]
g21_all["r_d2"] = df["rday"].shift(2).loc[g21_all.index]
g21_all["fri_ene"] = np.where(g21_all.dow==4, g21_all.ENE_pre_s, 0.0)
g21_all = g21_all.dropna()
R_a = g21_all[[f"r{j}" for j in range(12)]].values
X_a = np.column_stack([np.ones(len(g21_all)), g21_all[["bomb_m","bomb_w","bomb_f","fri_ene","r_d1","r_d2"]].values])
Res_a = R_a - X_a @ np.linalg.lstsq(X_a, R_a, rcond=None)[0]
print("  21-24 ALL after bombs+fri_ene+r_d1+r_d2 offC:", round(np.corrcoef(Res_a.T)[np.triu_indices(12,1)].mean(), 4))
print("  21-24 ALL after bombs+fri_ene+r_d1+r_d2 rday std:", round(Res_a.sum(axis=1).std()*1e4, 1))
print("  21-24 ALL non-bomb day means after bombs+fri_ene+r_d1+r_d2:", [round(Res_a[g21_all.dow==dw].sum(axis=1).mean()*1e4, 1) for dw in range(5)])
# Check remaining daily AC(1..15) of Res_a!
rd_a = Res_a.sum(axis=1)
print("  21-24 Res_a Daily AC(1..12):", " ".join(f"L{l}:{np.corrcoef(rd_a[:-l], rd_a[l:])[0,1]:+.3f}" for l in range(1, 13)))
# Check 2021-24 `r_d2` for EACH weekday separately (after removing bombs & fri_ene)!
print("  21-24 Res(bombs+fri_ene) corr(r_d2, res) by dow:")
X_b2 = np.column_stack([np.ones(len(g21_all)), g21_all[["bomb_m","bomb_w","bomb_f","fri_ene"]].values])
res_b2 = g21_all["rday"].values - X_b2 @ np.linalg.lstsq(X_b2, g21_all["rday"].values, rcond=None)[0]
for dw, nm in enumerate(["MON","TUE","WED","THU","FRI"]):
    md = g21_all.dow.values == dw
    print(f"    {nm}: r_d1={np.corrcoef(g21_all.r_d1.values[md], res_b2[md])[0,1]:+.3f}  r_d2={np.corrcoef(g21_all.r_d2.values[md], res_b2[md])[0,1]:+.3f}  sd={res_b2[md].std()*1e4:.1f}")
