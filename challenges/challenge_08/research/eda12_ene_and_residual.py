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

d_idx = h.index[h["hour"] == 8].values
dates = h.loc[d_idx, "date"].values
n_days = len(d_idx)
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)
cats = sorted(n_in["category"].unique())

cols = {
    "date": dates, "year": h.loc[d_idx, "year"].values,
    "hy": h.loc[d_idx, "hy"].values,
    "dow": pd.to_datetime(dates).dayofweek, "dom": pd.to_datetime(dates).day,
    "open": h["open"].values[d_idx], "close": h["close"].values[d_idx + 11],
    "rday": h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0,
}
for j in range(12):
    cols[f"r{j}"] = h["ret"].values[d_idx + j]
for c in cats:
    sub = n_in[n_in["category"] == c]
    for w in ["after_close", "pre_open", "intraday"]:
        sw = sub[sub["window"] == w]; t = f"{c[:3]}_{w[:3]}"
        cols[f"{t}_p"] = sw.groupby("d")["pos"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{t}_n"] = sw.groupby("d")["neg"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{t}_s"] = cols[f"{t}_p"] - cols[f"{t}_n"]
        cols[f"{t}_c"] = cols[f"{t}_p"] + cols[f"{t}_n"]
        cols[f"{t}_ps"] = sw[sw["pos"]==1].groupby("d")["strength"].sum().reindex(range(n_days), fill_value=0).values
        cols[f"{t}_ns"] = sw[sw["neg"]==1].groupby("d")["strength"].sum().reindex(range(n_days), fill_value=0).values
df = pd.DataFrame(cols)
df["I"] = (df["INV_pre_n"] >= 1).astype(int)
df["M"] = (df["MAC_pre_n"] >= 1).astype(int)
df["P"] = (df["PRO_aft_p"] >= 1).astype(int)
df["bomb_m"] = ((df.year<=2024)&(df.dow==0)&(df.M==0)).astype(int)
df["bomb_w"] = ((df.year<=2024)&(df.dow==2)&(df.P==0)).astype(int)
df["bomb_f"] = ((df.year<=2024)&(df.dow==4)&(df.I==0)).astype(int)

# Compute residualized rday in 2021-24
g21 = df[df.year.between(2021,2024)].copy()
Xb = np.column_stack([np.ones(len(g21)), g21[["bomb_m","bomb_w","bomb_f"]].values])
g21["res_d"] = g21["rday"].values - Xb @ np.linalg.lstsq(Xb, g21["rday"].values, rcond=None)[0]
g25 = df[df.year>=2025].copy()
g25["res_d"] = g25["rday"].values

print("=== 1. CHECK `ENERGY_COSTS` `pre_open` (AND ALL WINDOWS) ACROSS ALL 5 WEEKDAYS & ALL 12 HALF-YEARS! ===")
for col in ["ENE_pre_p", "ENE_pre_n", "ENE_pre_s", "ENE_pre_ps", "ENE_pre_ns", "ENE_aft_s", "PRO_aft_n"]:
    print(f"\n--- {col} -> res_d (by dow) ---")
    for dw in range(5):
        s1 = g21[g21.dow==dw]; s2 = g25[g25.dow==dw]
        c1 = np.corrcoef(s1[col], s1["res_d"])[0,1]; t1 = c1*np.sqrt(len(s1))
        c2 = np.corrcoef(s2[col], s2["res_d"])[0,1]; t2 = c2*np.sqrt(len(s2))
        print(f"  dow={dw}: 21-24={c1:+.3f}(t={t1:+.2f})  25-26={c2:+.3f}(t={t2:+.2f})")
    # Overall
    c1 = np.corrcoef(g21[col], g21["res_d"])[0,1]; t1 = c1*np.sqrt(len(g21))
    c2 = np.corrcoef(g25[col], g25["res_d"])[0,1]; t2 = c2*np.sqrt(len(g25))
    print(f"  ALL  : 21-24={c1:+.3f}(t={t1:+.2f})  25-26={c2:+.3f}(t={t2:+.2f})")

print("\n=== 2. CHECK `ENE_pre_s` (ALL DAYS & FRI) BY HALF-YEAR (12 periods!) ===")
df["res_d"] = df["rday"]
df.loc[g21.index, "res_d"] = g21["res_d"]
for hy, g in df.groupby("hy"):
    if len(g) < 50: continue
    c_ep = np.corrcoef(g["ENE_pre_p"], g["res_d"])[0,1]
    c_en = np.corrcoef(g["ENE_pre_n"], g["res_d"])[0,1]
    c_es = np.corrcoef(g["ENE_pre_s"], g["res_d"])[0,1]
    c_es_val = np.corrcoef(g["ENE_pre_ps"] - g["ENE_pre_ns"], g["res_d"])[0,1]
    gf = g[g.dow==4]
    c_f_ep = np.corrcoef(gf["ENE_pre_p"], gf["res_d"])[0,1]
    c_f_en = np.corrcoef(gf["ENE_pre_n"], gf["res_d"])[0,1]
    c_f_pn = np.corrcoef(gf["PRO_aft_n"], gf["res_d"])[0,1]
    print(f"  {hy}: ALL ENE_p={c_ep:+.3f} ENE_n={c_en:+.3f} ENE_s={c_es:+.3f} ENE_v={c_es_val:+.3f} | FRI: ENE_p={c_f_ep:+.2f} ENE_n={c_f_en:+.2f} PRO_an={c_f_pn:+.2f}")

print("\n=== 3. CHECK *GLOBAL* (BOTH 21-24 res_d AND 25-26) `dow x (cat, win, p/n/s/c)` WITH SAME SIGN! ===")
hits = []
for dw in range(5):
    s1 = g21[g21.dow==dw]; s2 = g25[g25.dow==dw]
    for col in [c for c in df.columns if c.endswith(("_p","_n","_s","_c","_ps","_ns"))]:
        if s1[col].std()==0 or s2[col].std()==0: continue
        c1 = np.corrcoef(s1[col], s1["res_d"])[0,1]; t1 = c1*np.sqrt(len(s1))
        c2 = np.corrcoef(s2[col], s2["res_d"])[0,1]; t2 = c2*np.sqrt(len(s2))
        if c1*c2 > 0 and abs(t1) > 1.8 and abs(t2) > 1.8:
            hits.append((abs(t1)+abs(t2), dw, col, c1, t1, c2, t2))
print(f"  Found {len(hits)} consistent dow x news across BOTH eras (|t1|>1.8 & |t2|>1.8):")
for _, dw, col, c1, t1, c2, t2 in sorted(hits, reverse=True)[:25]:
    print(f"    dow={dw} {col:12s}: 21-24={c1:+.3f}(t={t1:+.2f})  25-26={c2:+.3f}(t={t2:+.2f})")

print("\n=== 4. CHECK *ALL* DAYS (NO DOW FILTER) `news` ACROSS BOTH 21-24 res_d AND 25-26! ===")
hits_all = []
for col in [c for c in df.columns if c.endswith(("_p","_n","_s","_c","_ps","_ns"))]:
    if g21[col].std()==0 or g25[col].std()==0: continue
    for tgt in ["r0", "res_d"]:
        c1 = np.corrcoef(g21[col], g21[tgt])[0,1]; t1 = c1*np.sqrt(len(g21))
        c2 = np.corrcoef(g25[col], g25[tgt])[0,1]; t2 = c2*np.sqrt(len(g25))
        if c1*c2 > 0 and abs(t1) > 1.5 and abs(t2) > 1.5:
            hits_all.append((abs(t1)+abs(t2), col, tgt, c1, t1, c2, t2))
print(f"  Found {len(hits_all)} consistent all-day news across BOTH eras (|t1|>1.5 & |t2|>1.5):")
for _, col, tgt, c1, t1, c2, t2 in sorted(hits_all, reverse=True)[:20]:
    print(f"    {col:12s}->{tgt:5s}: 21-24={c1:+.3f}(t={t1:+.2f})  25-26={c2:+.3f}(t={t2:+.2f})")

print("\n=== 5. *CHECK* `ENE_pre_n` AND `ENE_pre_p` *EXACT* MEAN rday (bps) IN 2021-24 (res_d) AND 2025-26! ===")
for lbl, g in [("2021-24 res_d", g21), ("2025-26", g25)]:
    print(f"\n  {lbl} ENE_pre_s (pos-neg) -> mean res_d (bps):")
    print(g.groupby(g["ENE_pre_s"].clip(-2,2)).agg(n=("res_d","count"), r0=("r0",lambda x:x.mean()*1e4), rday=("res_d",lambda x:x.mean()*1e4), sd=("res_d",lambda x:x.std()*1e4)).round(1).to_string())
    print(f"  {lbl} ENE_pre_p / ENE_pre_n pivot (mean res_d bps):")
    print((g.pivot_table(index=g["ENE_pre_p"].clip(upper=2), columns=g["ENE_pre_n"].clip(upper=2), values="res_d", aggfunc="mean")*1e4).round(1).to_string())
    print(f"  {lbl} ENE_pre (n_s = ps - ns) -> corr with r0..r11:")
    ev = (g["ENE_pre_ps"] - g["ENE_pre_ns"]).values
    print("   ", " ".join(f"{8+j:02d}:{np.corrcoef(ev, g[f'r{j}'].values)[0,1]:+.3f}" for j in range(12)))
    print(f"  {lbl} ENE_pre_n==1 strength decile -> rday:")
    m1 = g["ENE_pre_n"] == 1
    if m1.sum() > 20:
        sub1 = g[m1].copy()
        sub1["q"] = pd.qcut(sub1["ENE_pre_ns"], 5, labels=False)
        print("   ", (sub1.groupby("q")["res_d"].mean()*1e4).round(1).to_dict())
    print(f"  {lbl} ENE_pre_p==1 strength decile -> rday:")
    m2 = g["ENE_pre_p"] == 1
    if m2.sum() > 20:
        sub2 = g[m2].copy()
        sub2["q"] = pd.qcut(sub2["ENE_pre_ps"], 5, labels=False)
        print("   ", (sub2.groupby("q")["res_d"].mean()*1e4).round(1).to_dict())

print("\n=== 6. CHECK `ENE_pre_s` IN 2021-24 FOR *NON-BOMB* DAYS BY `r0..r11` AND *IS THERE* AN `ENE` EFFECT ON `r_next` OR `vol`? ===")
for lbl, g in [("2021-24 res_d", g21), ("2025-26", g25)]:
    for col in ["ENE_pre_p", "ENE_pre_n", "ENE_aft_p", "ENE_aft_n", "ENE_int_p", "ENE_int_n"]:
        r_d = np.corrcoef(g[col], g["res_d"])[0,1]
        r_abs = np.corrcoef(g[col], g["res_d"].abs())[0,1]
        r_n = np.corrcoef(g[col].iloc[:-1], g["res_d"].iloc[1:])[0,1]
        if max(abs(r_d), abs(r_abs), abs(r_n)) > 0.06:
            print(f"  {lbl:14s} {col}: r_day={r_d:+.3f} r_|day|={r_abs:+.3f} r_next={r_n:+.3f}")

print("\n=== 7. CHECK *EXACT* `2021-24` `non-bomb` `offC = +0.0209`! WHY IS IT +0.0209 (NOT 0.000)? ===")
# Check pairwise correlation matrix of res_d's hourly components, and check if `Tue`, `Thu`, `Mon M=1`, `Wed P=1`, `Fri I=1` EACH have offC > 0!
for dw, nm in [(0,"MON(M=1)"), (1,"TUE"), (2,"WED(P=1)"), (3,"THU"), (4,"FRI(I=1)")]:
    sub = g21[g21.dow == dw]
    if dw == 0: sub = sub[sub.M == 1]
    if dw == 2: sub = sub[sub.P == 1]
    if dw == 4: sub = sub[sub.I == 1]
    C = np.corrcoef(sub[[f"r{j}" for j in range(12)]].values.T)
    print(f"  21-24 {nm:10s} (n={len(sub):3d}): mean={sub.rday.mean()*1e4:+5.1f} sd={sub.rday.std()*1e4:5.1f} offC={C[np.triu_indices(12,1)].mean():+.4f} "
          f"r_d1={np.corrcoef(df.rday.shift(1).loc[sub.index].dropna(), sub.loc[df.rday.shift(1).loc[sub.index].notna(),'rday'])[0,1]:+.3f} "
          f"r_d2={np.corrcoef(df.rday.shift(2).loc[sub.index].dropna(), sub.loc[df.rday.shift(2).loc[sub.index].notna(),'rday'])[0,1]:+.3f}")

print("\n=== 8. CHECK *2021-24* `non-bomb` `TUE` & `THU`: IS THERE A *HIDDEN* `news` EFFECT ON `TUE` OR `THU`?! ===")
for dw, nm in [(1,"TUE"), (3,"THU"), (0,"MON(M=1)"), (2,"WED(P=1)"), (4,"FRI(I=1)")]:
    sub = g21[g21.dow == dw]
    if dw == 0: sub = sub[sub.M == 1]
    if dw == 2: sub = sub[sub.P == 1]
    if dw == 4: sub = sub[sub.I == 1]
    hits_d = []
    for col in [c for c in df.columns if c.endswith(("_p","_n","_s","_c"))]:
        if sub[col].std()==0: continue
        r = np.corrcoef(sub[col], sub["rday"])[0,1]
        t = r*np.sqrt(len(sub))
        if abs(t) > 2.5:
            hits_d.append((abs(t), col, r, t))
    if hits_d:
        print(f"  21-24 {nm:10s}: " + "  ".join(f"{col}:{r:+.3f}({t:+.1f})" for _, col, r, t in sorted(hits_d, reverse=True)[:8]))
    # Check extreme |rday| > 300 on Mon(M=1), Wed(P=1), Fri(I=1) — are they Poisson(0.05) background leaks?!
    ext = sub[sub.rday.abs() > 0.03]
    if len(ext) > 0:
        print(f"    Extreme (|rday|>300) count={len(ext)} -> rday={np.round(ext.rday.values*1e4,0).astype(int).tolist()}")

print("\n=== 9. CHECK *ALL* `news` `ENE` `INV` `MAC` `PRO` + `2021-24` `L1=-0.10, L2=-0.17` vs `2025-26` `L1=+0.07, L2=-0.09, L4=+0.10, L6=-0.10, L8=+0.11, L12=+0.12`! ===")
# Check if `2021-24` res_d ALSO has L4, L6, L8, L12, AND check `p_open` residualization (exact AR/OU check on BOTH)!
for lbl, g in [("2021-24 res_d", g21), ("2025-26", g25)]:
    y = g["res_d"].values
    p = g["open"].values
    p_s = (p - p.mean()) / p.std()
    print(f"  {lbl:14s}: corr(p, res_d)={np.corrcoef(p_s, y)[0,1]:+.3f} | corr(r_p1, res_d)={np.corrcoef(y[:-1], y[1:])[0,1]:+.3f} | corr(r_p2, res_d)={np.corrcoef(y[:-2], y[2:])[0,1]:+.3f}")
    # Test if `r_d2` is just a proxy for `p_open - p_open[d-2]` or `p_open - p_open[d-1]`!
    # Regression: rday[t] ~ rday[t-1] + rday[t-2] + p[t]
    X = np.column_stack([np.ones(len(y)-2), y[1:-1], y[:-2], p_s[2:]])
    yt = y[2:]
    b = np.linalg.lstsq(X, yt, rcond=None)[0]
    rs = yt - X @ b
    se = np.sqrt(np.diag(np.sum(rs**2)/(len(yt)-4) * np.linalg.inv(X.T @ X)))
    print(f"    OLS yt ~ r_p1 + r_p2 + p_lvl: " + " ".join(f"{nm}:{bv:+.4f}({tv:+.2f})" for nm, bv, tv in zip(["const","r_p1","r_p2","p_lvl"], b, b/se)))
    # Also test: is rday[t] driven by rday[t-2] - rday[t-1]? or rday[t-1] + rday[t-2]?
    # Test non-linear / signed rday[t-2] by weekday AND by price!
    print(f"    r_p2 effect by |r_p2| tercile: ", end="")
    df_t = pd.DataFrame({"rp2": y[:-2], "yt": y[2:]})
    df_t["q"] = pd.qcut(df_t["rp2"].abs(), 3, labels=["small","med","big"])
    for q in ["small","med","big"]:
        sq = df_t[df_t.q==q]
        print(f"{q}:{np.corrcoef(sq.rp2, sq.yt)[0,1]:+.3f} ", end="")
    print()

# Check exact *PRICE LEVEL* equilibrium vs rolling mean!
print("\n=== 10. TEST `price` vs `rolling_mean(price, W)` (NO LOOKAHEAD!) ON 2021-24 res_d & 2025-26 ===")
p_all = df["open"].values
for W in [5, 10, 20, 40, 60, 120, 240, 500]:
    ma = pd.Series(p_all).rolling(W).mean().values
    dev = (p_all - ma) / ma
    parts = []
    for lbl, idx_m in [("21-24", df.year.between(2021,2024).values), ("25-26", (df.year>=2025).values)]:
        ok = idx_m & np.isfinite(dev)
        r = np.corrcoef(dev[ok], df["res_d"].values[ok])[0, 1]
        t = r * np.sqrt(ok.sum())
        parts.append(f"{lbl}:{r:+.3f}({t:+.2f})")
    print(f"  (p - SMA{W:3d})/SMA: " + "  ".join(parts))
