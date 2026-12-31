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
h["hy"] = h["year"].astype(str) + np.where(h["timestamp"].dt.month <= 6, "H1", "H2")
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
n_days = len(d_idx)
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)
cats = sorted(n_in["category"].unique())

cols = {
    "date": dates, "year": h.loc[d_idx, "year"].values,
    "hy": h.loc[d_idx, "hy"].values, "qtr": h.loc[d_idx, "qtr"].values,
    "dow": pd.to_datetime(dates).dayofweek,
    "rday": h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0,
    "r08": h["ret"].values[d_idx],
    "r09_19": h["close"].values[d_idx + 11] / h["open"].values[d_idx + 1] - 1.0,
}
for j in range(12):
    cols[f"r{j}"] = h["ret"].values[d_idx + j]
for c in ["INVENTORIES","MACRO","PRODUCTION","ENERGY_COSTS"]:
    sub = n_in[n_in["category"] == c]
    for w in ["after_close","pre_open","intraday"]:
        sw = sub[sub["window"] == w]; t = f"{c[:3]}_{w[:3]}"
        cols[f"{t}_p"] = sw.groupby("d")["pos"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{t}_n"] = sw.groupby("d")["neg"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{t}_s"] = cols[f"{t}_p"] - cols[f"{t}_n"]
        cols[f"{t}_c"] = cols[f"{t}_p"] + cols[f"{t}_n"]
        cols[f"{t}_v"] = sw.groupby("d").apply(lambda g: (g["sgn"]*g["strength"]).sum()).reindex(range(n_days), fill_value=0).values
df = pd.DataFrame(cols)
df["I"] = (df["INV_pre_n"] >= 1).astype(int)
df["M"] = (df["MAC_pre_n"] >= 1).astype(int)
df["P"] = (df["PRO_aft_p"] >= 1).astype(int)
df["r_d1"] = df["rday"].shift(1)
df["r_d2"] = df["rday"].shift(2)
df["r_d3"] = df["rday"].shift(3)
df["bomb_m"] = ((df.year<=2024)&(df.dow==0)&(df.M==0)).astype(int)
df["bomb_w"] = ((df.year<=2024)&(df.dow==2)&(df.P==0)).astype(int)
df["bomb_f"] = ((df.year<=2024)&(df.dow==4)&(df.I==0)).astype(int)
g21_m = df.year.between(2021, 2024)
Xb = np.column_stack([np.ones(g21_m.sum()), df.loc[g21_m, ["bomb_m","bomb_w","bomb_f"]].values])
df["res_d"] = df["rday"].values
df.loc[g21_m, "res_d"] = df.loc[g21_m, "rday"].values - Xb @ np.linalg.lstsq(Xb, df.loc[g21_m, "rday"].values, rcond=None)[0]

print("=== 1. DEEP FORENSICS: FRIDAY `ENE_pre` (IS `FRI ENE_pre_s` A REAL 4TH PLANTED MECHANISM?) ===")
for lbl, m in [("2021-24 FRI I==1", g21_m & (df.dow==4) & (df.I==1)),
               ("2021-24 FRI I==0", g21_m & (df.dow==4) & (df.I==0)),
               ("2021-24 FRI ALL(res)", g21_m & (df.dow==4)),
               ("2025-26 FRI ALL", (df.year>=2025) & (df.dow==4))]:
    g = df[m]
    col_y = "res_d" if "res" in lbl else "rday"
    print(f"\n--- {lbl} (n={len(g)}) ---")
    print("  By ENE_pre_s (pos-neg):")
    print(g.groupby(g["ENE_pre_s"].clip(-2,2)).agg(n=(col_y,"count"), mean=(col_y, lambda x: x.mean()*1e4), sd=(col_y, lambda x: x.std()*1e4)).round(1).to_string())
    print("  By (ENE_pre_p, ENE_pre_n):")
    print((g.pivot_table(index=g["ENE_pre_p"].clip(upper=2), columns=g["ENE_pre_n"].clip(upper=2), values=col_y, aggfunc="mean")*1e4).round(1).to_string())
    # Hourly profile of ENE_pre_s on FRI!
    print("  Corr(ENE_pre_s, r_h):", " ".join(f"{8+j:02d}:{np.corrcoef(g.ENE_pre_s, g[f'r{j}'])[0,1]:+.2f}" for j in range(12)))
    # Check ENE_pre count distribution on FRI vs non-FRI!
    print("  ENE_pre_p mean:", round(g.ENE_pre_p.mean(),3), "ENE_pre_n mean:", round(g.ENE_pre_n.mean(),3))
    print("  Corr(ENE_pre_p, ENE_pre_n):", round(np.corrcoef(g.ENE_pre_p, g.ENE_pre_n)[0,1], 3))

print("\n=== 2. CHECK `ENERGY_COSTS` `pre_open` BY `dow` — COUNT DISTRIBUTION & STRENGTH! ===")
for dw, nm in enumerate(["MON","TUE","WED","THU","FRI"]):
    g = df[df.dow == dw]
    # Check p(0), p(1), p(2) for ENE_pre_p and ENE_pre_n!
    print(f"  {nm}: ENE_pre_p={g.ENE_pre_p.value_counts().sort_index().to_dict()}  ENE_pre_n={g.ENE_pre_n.value_counts().sort_index().to_dict()}  "
          f"mean_day_res_by_ENE_pre_s={((g.groupby(g.ENE_pre_s.clip(-1,1))['res_d'].mean())*1e4).round(1).to_dict()}")

print("\n=== 3. *WHOA!* CHECK `2021-24 FRI` `ENE_pre_s` BY EXACT YEAR (2021..2026!) & QUARTER! ===")
for yr in range(2021, 2027):
    g = df[(df.year==yr) & (df.dow==4)]
    c_s = np.corrcoef(g.ENE_pre_s, g.res_d)[0,1]
    c_p = np.corrcoef(g.ENE_pre_p, g.res_d)[0,1]
    c_n = np.corrcoef(g.ENE_pre_n, g.res_d)[0,1]
    t_s = c_s * np.sqrt(len(g))
    m_neg = g[g.ENE_pre_s < 0].res_d.mean()*1e4
    m_0 = g[g.ENE_pre_s == 0].res_d.mean()*1e4
    m_pos = g[g.ENE_pre_s > 0].res_d.mean()*1e4
    print(f"  {yr} FRI (n={len(g)}): r(ENE_pre_s)={c_s:+.3f}(t={t_s:+.2f}) [p:{c_p:+.2f} n:{c_n:+.2f}] | s<0:{m_neg:+5.1f} s=0:{m_0:+5.1f} s>0:{m_pos:+5.1f}")

print("\n=== 4. CHECK `FRI ENE_pre_s` *STRENGTH* AND *PUBLICATION HOUR* AND *NEWS COUNT*! ===")
gf = df[(df.year>=2021) & (df.dow==4)].copy()
for lbl, m in [("2021-24", gf.year<=2024), ("2025-26", gf.year>=2025)]:
    gg = gf[m]
    print(f"  {lbl} FRI: r(ENE_pre_s, res_d)={np.corrcoef(gg.ENE_pre_s, gg.res_d)[0,1]:+.3f}, r(ENE_pre_v, res_d)={np.corrcoef(gg.ENE_pre_v, gg.res_d)[0,1]:+.3f}")
    # Check extreme |res_d| > 250 on FRI!
    print(f"    {lbl} FRI big res_d > +200: n={(gg.res_d>0.02).sum()} -> ENE_pre_s={gg[gg.res_d>0.02].ENE_pre_s.tolist()} ENE_pre_p={gg[gg.res_d>0.02].ENE_pre_p.tolist()} ENE_pre_n={gg[gg.res_d>0.02].ENE_pre_n.tolist()}")
    print(f"    {lbl} FRI big res_d < -200: n={(gg.res_d<-0.02).sum()} -> ENE_pre_s={gg[gg.res_d<-0.02].ENE_pre_s.tolist()} ENE_pre_p={gg[gg.res_d<-0.02].ENE_pre_p.tolist()} ENE_pre_n={gg[gg.res_d<-0.02].ENE_pre_n.tolist()}")

# CHECK MON/TUE/WED/THU/FRI big res_d days! (Why did FRI I==1 have 5 days of -310..-379?!)
print("\n=== 5. *WAIT A SECOND!* CHECK `ENE_pre_n` ON `FRI I==1` FOR `res_d < -250`!! ===")
g21_f = df[g21_m & (df.dow==4) & (df.I==1)]
print("21-24 FRI I==1 rday < -250:")
print(g21_f[g21_f.rday < -0.025][["date","rday","ENE_pre_p","ENE_pre_n","ENE_aft_p","ENE_aft_n","MAC_pre_n","PRO_aft_p"]].assign(rday=lambda d:(d.rday*1e4).round(0)).to_string(index=False))
print("21-24 FRI I==1 rday > +150:")
print(g21_f[g21_f.rday > 0.015][["date","rday","ENE_pre_p","ENE_pre_n","ENE_aft_p","ENE_aft_n","MAC_pre_n","PRO_aft_p"]].assign(rday=lambda d:(d.rday*1e4).round(0)).to_string(index=False))
print("25-26 FRI rday < -180:")
g25_f = df[(df.year>=2025) & (df.dow==4)]
print(g25_f[g25_f.rday < -0.018][["date","rday","ENE_pre_p","ENE_pre_n","ENE_aft_p","ENE_aft_n","PRO_aft_n","INV_aft_n"]].assign(rday=lambda d:(d.rday*1e4).round(0)).to_string(index=False))
print("25-26 FRI rday > +150:")
print(g25_f[g25_f.rday > 0.015][["date","rday","ENE_pre_p","ENE_pre_n","ENE_aft_p","ENE_aft_n","PRO_aft_n","INV_aft_n"]].assign(rday=lambda d:(d.rday*1e4).round(0)).to_string(index=False))

print("\n=== 6. CHECK `FRI ENE_pre_s` IN 2021-24 ON *ALL* 100% EXACT `ENE_pre_p==0, ENE_pre_n==1` vs `1,0` vs `0,0` vs `1,1` — CHECK `offC` & `sd`! ===")
for lbl, m in [("2021-24 FRI (res)", g21_m & (df.dow==4)), ("2025-26 FRI", (df.year>=2025) & (df.dow==4))]:
    gg = df[m]
    print(f"  {lbl}:")
    for p, n_v in [(0,0), (1,0), (0,1), (1,1)]:
        sub = gg[(gg.ENE_pre_p==p) & (gg.ENE_pre_n==n_v)]
        if len(sub) < 5: continue
        C = np.corrcoef(sub[[f"r{j}" for j in range(12)]].values.T)
        print(f"    (p={p}, n={n_v}): n={len(sub):3d} mean={sub.res_d.mean()*1e4:+6.1f} sd={sub.res_d.std()*1e4:5.1f} offC={C[np.triu_indices(12,1)].mean():+.3f}")

print("\n=== 7. CHECK `r_d2` WITH `FRI ENE_pre_s` & `NON-BOMB` DAYS (2021-24) — HOW MUCH OF `r_d2` IS LEFT?! ===")
# Regress res_d on r_d1, r_d2, (dow==4)*ENE_pre_s, ENE_pre_s, r19_prev!
df["r19_p"] = df["r11"].shift(1)
df["fri_ene"] = np.where(df.dow==4, df.ENE_pre_s, 0.0)
for lbl, m in [("2021-24", g21_m), ("2025-26", df.year>=2025), ("ALL 21-26", df.year>=2021)]:
    g = df[m].dropna(subset=["r_d1","r_d2","r19_p"])
    X = np.column_stack([np.ones(len(g)), g["r_d1"], g["r_d2"], g["fri_ene"], g["ENE_pre_s"]])
    y = g["res_d"].values
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    rs = y - X @ b
    se = np.sqrt(np.diag(np.sum(rs**2)/(len(y)-X.shape[1]) * np.linalg.inv(X.T @ X)))
    print(f"  {lbl:10s} (R2={1-np.var(rs)/np.var(y):.4f}): " + " ".join(f"{nm}:{bv:+.4f}({tv:+.2f})" for nm, bv, tv in zip(["c","r_d1","r_d2","fri_ene","ene_all"], b, b/se)))

# Check ALSO: `r_d2` on days where d-2 was NOT a bomb AND d is NOT a bomb!
g21_nb = df[g21_m].copy()
g21_nb["ab"] = ((g21_nb.bomb_m==1)|(g21_nb.bomb_w==1)|(g21_nb.bomb_f==1)).astype(int)
g21_nb["ab_p1"] = g21_nb["ab"].shift(1)
g21_nb["ab_p2"] = g21_nb["ab"].shift(2)
clean = g21_nb[(g21_nb.ab==0) & (g21_nb.ab_p2==0) & g21_nb.r_d2.notna()]
print(f"\n  2021-24 CLEAN (neither d nor d-2 was a bomb, n={len(clean)}): corr(r_d2, rday)={np.corrcoef(clean.r_d2, clean.rday)[0,1]:+.4f} (t={np.corrcoef(clean.r_d2, clean.rday)[0,1]*np.sqrt(len(clean)):+.2f})")
clean1 = g21_nb[(g21_nb.ab==0) & (g21_nb.ab_p1==0) & g21_nb.r_d1.notna()]
print(f"  2021-24 CLEAN (neither d nor d-1 was a bomb, n={len(clean1)}): corr(r_d1, rday)={np.corrcoef(clean1.r_d1, clean1.rday)[0,1]:+.4f} (t={np.corrcoef(clean1.r_d1, clean1.rday)[0,1]*np.sqrt(len(clean1)):+.2f})")
bomb_p2 = g21_nb[(g21_nb.ab==0) & (g21_nb.ab_p2==1) & g21_nb.r_d2.notna()]
print(f"  2021-24 BOMB AT d-2 (d not bomb, n={len(bomb_p2)}): corr(r_d2, rday)={np.corrcoef(bomb_p2.r_d2, bomb_p2.rday)[0,1]:+.4f} (t={np.corrcoef(bomb_p2.r_d2, bomb_p2.rday)[0,1]*np.sqrt(len(bomb_p2)):+.2f})")
bomb_p2_y = g21_nb[(g21_nb.ab==0) & (g21_nb.ab_p2==1) & (g21_nb.r_d2 < 0)]
bomb_p2_p = g21_nb[(g21_nb.ab==0) & (g21_nb.ab_p2==1) & (g21_nb.r_d2 > 0)]
print(f"    When bomb d-2 < 0 (Mon/Wed crash, n={len(bomb_p2_y)}): d mean rday={bomb_p2_y.rday.mean()*1e4:+.1f} bps")
print(f"    When bomb d-2 > 0 (Fri spike, n={len(bomb_p2_p)}): d mean rday={bomb_p2_p.rday.mean()*1e4:+.1f} bps")
