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
n_in["ph"] = n_in["timestamp"].dt.hour

d_idx = h.index[h["hour"] == 8].values
dates = h.loc[d_idx, "date"].values
n_days = len(d_idx)
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)
cats = sorted(n_in["category"].unique())

cols = {
    "date": dates, "year": h.loc[d_idx, "year"].values,
    "hy": h.loc[d_idx, "hy"].values,
    "dow": pd.to_datetime(dates).dayofweek,
    "dom": pd.to_datetime(dates).day,
    "month": pd.to_datetime(dates).month,
    "wom": (pd.to_datetime(dates).day - 1) // 7,
    "open": h["open"].values[d_idx], "close": h["close"].values[d_idx + 11],
    "rday": h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0,
    "r08": h["ret"].values[d_idx],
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
# Also residualize out FRI ENE_pre_s!
df["fri_ene"] = np.where(df.dow==4, df.ENE_pre_s, 0.0)
m_all = df.year >= 2021
df["r_d1"] = df["rday"].shift(1)
df["r_d2"] = df["rday"].shift(2)

print("=== 1. FULL (9 CAT x 3 WIN x 5 DOW) SCAN ON ALL 2021-26 `res_d` (AFTER BOMBS, CHECK BOTH ERAS!) ===")
hits = []
for dw in range(5):
    for c in cats:
        for w in ["aft","pre","int"]:
            col = f"{c[:3]}_{w}_s"
            sub = df[m_all & (df.dow==dw)]
            r_all = np.corrcoef(sub[col], sub["res_d"])[0, 1]
            t_all = r_all * np.sqrt(len(sub))
            s1 = sub[sub.year<=2024]; s2 = sub[sub.year>=2025]
            r1 = np.corrcoef(s1[col], s1["res_d"])[0, 1] if s1[col].std()>0 else 0
            r2 = np.corrcoef(s2[col], s2["res_d"])[0, 1] if s2[col].std()>0 else 0
            if abs(t_all) > 2.5 or (r1*r2 > 0 and abs(r1) > 0.14 and abs(r2) > 0.14):
                hits.append((abs(t_all), dw, col, r_all, t_all, r1, r2))
print("  Top hits (135 tests):")
for _, dw, col, ra, ta, r1, r2 in sorted(hits, reverse=True)[:15]:
    print(f"    dow={dw} {col:10s}: ALL={ra:+.3f}(t={ta:+.2f})  21-24={r1:+.3f}  25-26={r2:+.3f}")

# Also check `cnt` and `count==0` for (9 cat x 3 win x 5 dow) on BOTH eras!
hits0 = []
for dw in range(5):
    for c in cats:
        for w in ["aft","pre","int"]:
            for suf in ["_p","_n","_c"]:
                col = f"{c[:3]}_{w}{suf}"
                sub = df[m_all & (df.dow==dw)]
                x = (sub[col] == 0).astype(float).values
                if x.std() == 0: continue
                ra = np.corrcoef(x, sub["res_d"])[0, 1]
                ta = ra * np.sqrt(len(sub))
                s1 = sub[sub.year<=2024]; s2 = sub[sub.year>=2025]
                x1 = (s1[col]==0).astype(float).values; x2 = (s2[col]==0).astype(float).values
                if x1.std()==0 or x2.std()==0: continue
                r1 = np.corrcoef(x1, s1["res_d"])[0, 1]
                r2 = np.corrcoef(x2, s2["res_d"])[0, 1]
                if abs(ta) > 2.9 or (r1*r2 > 0 and abs(r1) > 0.16 and abs(r2) > 0.16):
                    hits0.append((abs(ta), dw, col+"==0", ra, ta, r1, r2))
print("  Top count==0 hits (405 tests):")
for _, dw, col, ra, ta, r1, r2 in sorted(hits0, reverse=True)[:15]:
    print(f"    dow={dw} {col:13s}: ALL={ra:+.3f}(t={ta:+.2f})  21-24={r1:+.3f}  25-26={r2:+.3f}")

print("\n=== 2. CHECK `FRI ENE_pre_s` IN `2021-24` vs `2025-26` + CHECK `hour 13` NEWS SPIKE! ===")
# Why did hour 13 have 1514 news vs 630 at hour 12?!
print("News count by pub_hour (check 12 vs 13 vs 14):")
print(n_in["ph"].value_counts().sort_index().to_dict())
print("Check intraday news at pub_hour=13 (tradable 14:00) -> f1, f3, f6 (signed bps, t):")
for c in cats:
    sub = n_in[(n_in.ph==13) & (n_in.category==c)]
    idx = sub["t_idx"].values; sgn = sub["sgn"].values
    ok = idx + 5 < len(h)
    r1 = (h["close"].values[idx[ok]] / h["open"].values[idx[ok]] - 1) * sgn[ok] * 1e4
    r6 = (h["close"].values[idx[ok]+5] / h["open"].values[idx[ok]] - 1) * sgn[ok] * 1e4
    print(f"  ph=13 {c:17s} n={len(sub):3d}: f1={r1.mean():+5.1f}({r1.mean()/r1.std()*np.sqrt(len(r1)):+.1f})  f6={r6.mean():+5.1f}({r6.mean()/r6.std()*np.sqrt(len(r6)):+.1f})")

# Check exact `pub_hour x cat` for BOTH 21-24 & 25-26 (hourly ret at tradable bar)!
print("\nTop `pub_hour x cat` signed -> tradable bar ret0 (ALL 21-26, |t|>2.6):")
for ph in sorted(n_in["ph"].unique()):
    for c in cats:
        sub = n_in[(n_in.ph==ph) & (n_in.category==c) & (n_in.year>=2021)]
        if len(sub) < 50: continue
        idx = sub["t_idx"].values; sgn = sub["sgn"].values
        r0 = (h["close"].values[idx] / h["open"].values[idx] - 1) * sgn * 1e4
        t0 = r0.mean() / r0.std() * np.sqrt(len(r0))
        if abs(t0) > 2.6:
            m1 = sub.year<=2024; m2 = sub.year>=2025
            print(f"  ph={ph:2d} {c:17s} n={len(sub):4d}: ALL={r0.mean():+5.1f}({t0:+.2f}) 21-24={r0[m1].mean():+5.1f} 25-26={r0[m2].mean():+5.1f}")

print("\n=== 3. CHECK `2025-26` EVEN-LAG / 4-DAY CYCLE BY HALF-YEAR! ===")
for hy, g in df[df.year >= 2021].groupby("hy"):
    if len(g) < 50: continue
    rd = g["res_d"].values
    print(f"  {hy}: " + " ".join(f"L{l}:{np.corrcoef(rd[:-l], rd[l:])[0,1]:+.2f}" for l in [1,2,3,4,6,8,10,12]))

print("\n=== 4. CHECK *CALENDAR* PATTERNS ACROSS BOTH ERAS (res_d) ===")
# day-of-month, week-of-month, turn-of-month (last 2 / first 2), month, parity of date!
for name, col in [("dom", "dom"), ("wom", "wom"), ("month", "month"), ("dow", "dow")]:
    s1 = df[g21_m].groupby(col)["res_d"].mean()*1e4
    s2 = df[df.year>=2025].groupby(col)["res_d"].mean()*1e4
    common = s1.index.intersection(s2.index)
    r_cc = np.corrcoef(s1[common], s2[common])[0, 1]
    print(f"  {name:6s} corr(21-24 means, 25-26 means) = {r_cc:+.3f}")
    if name in ["wom", "dow"]:
        print(f"    21-24: {s1.round(1).to_dict()}")
        print(f"    25-26: {s2.round(1).to_dict()}")
# Check dom where |21-24| and |25-26| both big same sign
s1 = df[g21_m].groupby("dom")["res_d"].agg(["mean","std","count"])
s2 = df[df.year>=2025].groupby("dom")["res_d"].agg(["mean","std","count"])
for d_val in range(1, 32):
    if d_val in s1.index and d_val in s2.index:
        t1 = s1.loc[d_val,"mean"] / s1.loc[d_val,"std"] * np.sqrt(s1.loc[d_val,"count"])
        t2 = s2.loc[d_val,"mean"] / s2.loc[d_val,"std"] * np.sqrt(s2.loc[d_val,"count"])
        if t1 * t2 > 0 and abs(t1) > 1.5 and abs(t2) > 1.5:
            print(f"    dom={d_val:2d}: 21-24={s1.loc[d_val,'mean']*1e4:+.1f}({t1:+.1f})  25-26={s2.loc[d_val,'mean']*1e4:+.1f}({t2:+.1f})")
# Check turn of month (dom <= 3 vs dom >= 28)
df["is_eom"] = (df["dom"] >= 28).astype(int)
df["is_bom"] = (df["dom"] <= 3).astype(int)
for col in ["is_eom", "is_bom"]:
    print(f"  {col}: 21-24={df[g21_m & (df[col]==1)].res_d.mean()*1e4:+.1f}  25-26={df[(df.year>=2025)&(df[col]==1)].res_d.mean()*1e4:+.1f}")

print("\n=== 5. CHECK `19:00 -> 08:00` DEEP MECHANISM: DOES `r18`, `r19`, `rday`, `after_close/pre_open` NEWS, OR `vol19` MATTER? ===")
df["r19_p"] = df["r11"].shift(1)
df["r18_p"] = df["r10"].shift(1)
df["r17_p"] = df["r9"].shift(1)
df["rday_p"] = df["rday"].shift(1)
df["vol19_p"] = pd.Series(h["volume_lots"].values[d_idx + 11]).shift(1).values
df["spr19_p"] = pd.Series(h["avg_spread_usd"].values[d_idx + 11]).shift(1).values
df["spr08"] = h["avg_spread_usd"].values[d_idx]
for lbl, m in [("21-24", g21_m), ("25-26", df.year>=2025), ("ALL  ", m_all)]:
    g = df[m].dropna(subset=["r19_p","r18_p","rday_p"])
    print(f"  {lbl}: r19_p->r08={np.corrcoef(g.r19_p,g.r0)[0,1]:+.3f}({np.corrcoef(g.r19_p,g.r0)[0,1]*np.sqrt(len(g)):+.2f}) | "
          f"r18_p->r08={np.corrcoef(g.r18_p,g.r0)[0,1]:+.3f} | r17_p->r08={np.corrcoef(g.r17_p,g.r0)[0,1]:+.3f} | r19_p->r09={np.corrcoef(g.r19_p,g.r1)[0,1]:+.3f}")
    print(f"         rday_p->r08={np.corrcoef(g.rday_p,g.r0)[0,1]:+.3f} | r19_p*(vol19_p)->r08={np.corrcoef(g.r19_p*g.vol19_p,g.r0)[0,1]:+.3f} | r19_p->r08_resid={np.corrcoef(g.r19_p, g.r0 - df.loc[g.index,'bomb_m']*(-0.0049) - df.loc[g.index,'bomb_w']*(-0.0063) - df.loc[g.index,'bomb_f']*(0.0052))[0,1]:+.3f}")
    # Check by weekday!
    print(f"         r19_p->r08 by dow: " + " ".join(f"{dw}:{np.corrcoef(g[g.dow==dw].r19_p, g[g.dow==dw].r0)[0,1]:+.2f}" for dw in range(5)))

print("\n=== 6. CHECK `r_d1`, `r_d2` *ON* `r_08..19` BY `|r19_p|` & VOL-SCALING! ===")
df["vol_d20"] = df["rday"].shift(1).rolling(20).std()
df["r_d2_z"] = df["r_d2"] / df["vol_d20"].shift(2)
df["r_d1_z"] = df["r_d1"] / df["vol_d20"].shift(1)
df["r19_z"] = df["r19_p"] / df["r19_p"].rolling(20).std().shift(1)
for lbl, m in [("21-24", g21_m), ("25-26", df.year>=2025), ("ALL  ", m_all)]:
    g = df[m].dropna(subset=["r_d2_z","r_d1_z","r19_z"])
    print(f"  {lbl}: r_d2={np.corrcoef(g.r_d2, g.res_d)[0,1]:+.3f} vs r_d2_z={np.corrcoef(g.r_d2_z, g.res_d)[0,1]:+.3f} | "
          f"r19_p->r08={np.corrcoef(g.r19_p, g.r0)[0,1]:+.3f} vs r19_z->r08={np.corrcoef(g.r19_z, g.r0)[0,1]:+.3f}")

print("\n=== 7. CHECK *INTRADAY* `h=08..19` `ret[t-1]` -> `ret[t]` IN `2025-26` AND `2021-24`! (NON-BOMB!) ===")
# Wait: we saw 19->08 is -0.129 in 25-26! Check ALL adjacent transitions (8->9, 9->10, ..., 18->19, 19->8) in 21-24 residualized AND 25-26!
g21 = df[g21_m].copy()
R21 = g21[[f"r{j}" for j in range(12)]].values
Xb21 = np.column_stack([np.ones(len(g21)), g21[["bomb_m","bomb_w","bomb_f","fri_ene"]].values])
Res21 = R21 - Xb21 @ np.linalg.lstsq(Xb21, R21, rcond=None)[0]
R25 = df[df.year>=2025][[f"r{j}" for j in range(12)]].values
print("  Adjacent bar AC (h -> h+1):")
for j in range(12):
    j_next = (j + 1) % 12
    if j == 11:
        c21 = np.corrcoef(Res21[:-1, j], Res21[1:, j_next])[0, 1]
        c25 = np.corrcoef(R25[:-1, j], R25[1:, j_next])[0, 1]
    else:
        c21 = np.corrcoef(Res21[:, j], Res21[:, j_next])[0, 1]
        c25 = np.corrcoef(R25[:, j], R25[:, j_next])[0, 1]
    print(f"    {8+j:02d}->{8+j_next:02d}: 21-24_res={c21:+.3f}({c21*np.sqrt(len(R21)):+.1f})  25-26={c25:+.3f}({c25*np.sqrt(len(R25)):+.1f})")
print("  Check SAME bar hour vs yday (h -> next day h):")
for j in range(12):
    c21 = np.corrcoef(Res21[:-1, j], Res21[1:, j])[0, 1]
    c25 = np.corrcoef(R25[:-1, j], R25[1:, j])[0, 1]
    print(f"    {8+j:02d}->{8+j:02d}: 21-24_res={c21:+.3f}  25-26={c25:+.3f}")

print("\n=== 8. CHECK `2021-24` `r_d2` *AND* `2025-26` `r_d2`: IS IT `r_d2` ON `d` OR `r_d1` ON `d` OR `r[h-24]`?! ===")
# Also check exact DAY 0 (2026-12-23 Wed!) context from end of history!
print("Last 5 days of history:")
print(df.tail(5)[["date","open","close","rday","r11","ENE_pre_p","ENE_pre_n","INV_pre_n","MAC_pre_n","PRO_aft_p"]].to_string(index=False))
