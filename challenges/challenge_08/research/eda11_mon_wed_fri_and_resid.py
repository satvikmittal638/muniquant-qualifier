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
    "hy": h.loc[d_idx, "hy"].values, "qtr": h.loc[d_idx, "qtr"].values,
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
df = pd.DataFrame(cols)
df["I"] = (df["INV_pre_n"] >= 1).astype(int)
df["M"] = (df["MAC_pre_n"] >= 1).astype(int)
df["P"] = (df["PRO_aft_p"] >= 1).astype(int)

# 1. Exact anatomy of the Mon M==0, Wed P==0, Fri I==0 bombs in 2021-24!
print("=== 1. EXACT ANATOMY OF MON (M==0), WED (P==0), FRI (I==0) IN 2021-24 AND 2025-26 ===")
for lbl, m in [("2021-24", df.year.between(2021,2024)), ("2025-26", df.year>=2025)]:
    print(f"\n--- {lbl} ---")
    for dw, dw_name, col in [(0,"MON","M"), (2,"WED","P"), (4,"FRI","I")]:
        g = df[m & (df.dow == dw)]
        g0 = g[g[col] == 0]
        g1 = g[g[col] == 1]
        print(f"  {dw_name} ({col}==0): n={len(g0):3d} rday={g0.rday.mean()*1e4:+6.1f} sd={g0.rday.std()*1e4:5.1f} q={np.round(np.quantile(g0.rday*1e4,[0.1,0.25,0.5,0.75,0.9]),0).astype(int).tolist()}")
        print(f"  {dw_name} ({col}==1): n={len(g1):3d} rday={g1.rday.mean()*1e4:+6.1f} sd={g1.rday.std()*1e4:5.1f} q={np.round(np.quantile(g1.rday*1e4,[0.1,0.25,0.5,0.75,0.9]),0).astype(int).tolist()}")
        # Print hourly mean on g0 and g1!
        print(f"    {dw_name} ({col}==0) h_mean: {[round(g0[f'r{j}'].mean()*1e4, 1) for j in range(12)]}")
        print(f"    {dw_name} ({col}==1) h_mean: {[round(g1[f'r{j}'].mean()*1e4, 1) for j in range(12)]}")
        # Check same-day off-diag corr on g0 and g1!
        c0 = np.corrcoef(g0[[f'r{j}' for j in range(12)]].values.T)[np.triu_indices(12,1)].mean() if len(g0)>12 else np.nan
        c1 = np.corrcoef(g1[[f'r{j}' for j in range(12)]].values.T)[np.triu_indices(12,1)].mean()
        print(f"    {dw_name} offC: {col}==0 -> {c0:+.3f}, {col}==1 -> {c1:+.3f}")

# Check ALL OTHER (dow, col) combos in 2021-24 and check if ANY residuals left on MON/WED/FRI (col==1) or TUE/THU!
print("\n=== 2. CHECK 2021-24 RESIDUALIZED (REMOVE MON M==0, WED P==0, FRI I==0!) ===")
g21 = df[df.year.between(2021,2024)].copy()
g21["bomb_m"] = ((g21.dow==0)&(g21.M==0)).astype(int)
g21["bomb_w"] = ((g21.dow==2)&(g21.P==0)).astype(int)
g21["bomb_f"] = ((g21.dow==4)&(g21.I==0)).astype(int)
g21["any_bomb"] = ((g21.bomb_m==1)|(g21.bomb_w==1)|(g21.bomb_f==1)).astype(int)
R21 = g21[[f"r{j}" for j in range(12)]].values
X_b = np.column_stack([np.ones(len(g21)), g21[["bomb_m","bomb_w","bomb_f"]].values])
B_b = np.linalg.lstsq(X_b, R21, rcond=None)[0]
Res21 = R21 - X_b @ B_b
print("  R2 on hourly returns from 3 bombs:", [round(1 - np.var(Res21[:,j])/np.var(R21[:,j]), 3) for j in range(12)])
print("  R2 on rday from 3 bombs:", round(1 - np.var(Res21.sum(axis=1))/np.var(R21.sum(axis=1)), 4))
Cr = np.corrcoef(Res21.T)
print("  Mean off-diag same-day corr AFTER removing 3 bombs:", round(Cr[np.triu_indices(12,1)].mean(), 4))
print("  Wait: ONLY NON-BOMB days (n={}):".format((g21.any_bomb==0).sum()))
nb = g21[g21.any_bomb==0]
Cnb = np.corrcoef(nb[[f"r{j}" for j in range(12)]].values.T)
print("    Non-bomb mean off-diag corr:", round(Cnb[np.triu_indices(12,1)].mean(), 4))
print("    Non-bomb rday std:", round(nb.rday.std()*1e4, 1), "mean:", round(nb.rday.mean()*1e4, 1))
print("    Non-bomb 17->19 corr:", round(np.corrcoef(nb.r9, nb.r11)[0,1], 4))
print("    Bomb-only off-diag corr:", round(np.corrcoef(g21[g21.any_bomb==1][[f"r{j}" for j in range(12)]].values.T)[np.triu_indices(12,1)].mean(), 4))
print("    Residualized rday std:", round(Res21.sum(axis=1).std()*1e4, 1))
# Check residualized daily AC!
res_d = Res21.sum(axis=1)
print("  2021-24 Residualized Daily AC (1..12):", " ".join(f"L{l}:{np.corrcoef(res_d[:-l], res_d[l:])[0,1]:+.3f}({np.corrcoef(res_d[:-l], res_d[l:])[0,1]*np.sqrt(len(res_d)-l):+.1f})" for l in range(1, 13)))
# Check 19->08 on residualized!
print("  2021-24 Residualized 19->08:", round(np.corrcoef(Res21[:-1,11], Res21[1:,0])[0,1], 4), "(t={:.2f})".format(np.corrcoef(Res21[:-1,11], Res21[1:,0])[0,1]*np.sqrt(len(Res21)-1)))
# Check 17->19 on residualized!
print("  2021-24 Residualized 17->19:", round(np.corrcoef(Res21[:,9], Res21[:,11])[0,1], 4), "(t={:.2f})".format(np.corrcoef(Res21[:,9], Res21[:,11])[0,1]*np.sqrt(len(Res21))))
# Check hourly AC(1..12) on residualized!
rh21 = Res21.ravel()
print("  2021-24 Residualized Hourly AC (1..12):", " ".join(f"L{l}:{np.corrcoef(rh21[:-l], rh21[l:])[0,1]:+.3f}" for l in range(1, 13)))
print("  2021-24 Residualized Hourly AC (19..27):", " ".join(f"L{l}:{np.corrcoef(rh21[:-l], rh21[l:])[0,1]:+.3f}" for l in range(19, 28)))
# Check bomb days -> did bombs depend on r_prev or r_prev2? Or did r_prev2 predict non-bomb days?
g21["res_d"] = res_d
g21["res_p1"] = g21["res_d"].shift(1)
g21["res_p2"] = g21["res_d"].shift(2)
g21["rd_p1"] = g21["rday"].shift(1)
g21["rd_p2"] = g21["rday"].shift(2)
gg = g21.dropna()
print("  2021-24 corr(rd_p2, res_d):", round(np.corrcoef(gg.rd_p2, gg.res_d)[0,1], 4), "corr(res_p2, res_d):", round(np.corrcoef(gg.res_p2, gg.res_d)[0,1], 4))
print("  2021-24 corr(rd_p1, res_d):", round(np.corrcoef(gg.rd_p1, gg.res_d)[0,1], 4), "corr(res_p1, res_d):", round(np.corrcoef(gg.res_p1, gg.res_d)[0,1], 4))
# Check if bomb probability depends on past returns!
print("  2021-24 corr(any_bomb, rd_p1):", round(np.corrcoef(gg.any_bomb, gg.rd_p1)[0,1], 4), "corr(any_bomb, rd_p2):", round(np.corrcoef(gg.any_bomb, gg.rd_p2)[0,1], 4))
print("  2021-24 mean(res_d) on bomb_m=1/w=1/f=1:", nb.rday.mean()*1e4)
# Check residualized rday correlations with ALL remaining news features in 2021-24!
print("  2021-24 Remaining news features predicting res_d (|t|>2.5):")
for col in [c for c in df.columns if c.endswith(("_p","_n","_s","_c"))]:
    x = g21[col].values
    if x.std() == 0: continue
    r = np.corrcoef(x, res_d)[0, 1]
    t = r * np.sqrt(len(res_d))
    if abs(t) > 2.5:
        print(f"    {col:12s} -> res_d: r={r:+.4f} (t={t:+.2f})")

print("\n=== 3. HUGE: CHECK *EXACT* `dow x (cat, win, sent)` SCAN IN 2025-2026 (AND 2025 vs 2026!) ===")
# Maybe in 2025-2026, the bombs moved to DIFFERENT (dow, cat, win, sent) OR DIFFERENT (dow, cat, win, count==0) OR DIFFERENT HOURS!!
g25 = df[df.year >= 2025].copy()
hits = []
for dw in range(5):
    sub25 = g25[g25.dow == dw]
    m25 = sub25.year == 2025
    m26 = sub25.year == 2026
    for col in [c for c in df.columns if c.endswith(("_p","_n","_s","_c"))]:
        x = sub25[col].values
        y = sub25["rday"].values
        if x[m25].std() == 0 or x[m26].std() == 0: continue
        r25 = np.corrcoef(x[m25], y[m25])[0, 1]
        r26 = np.corrcoef(x[m26], y[m26])[0, 1]
        rall = np.corrcoef(x, y)[0, 1]
        tall = rall * np.sqrt(len(x))
        if abs(tall) > 2.8 or (r25 * r26 > 0 and abs(r25) > 0.25 and abs(r26) > 0.25):
            hits.append((abs(tall), dw, col, rall, tall, r25, r26))
print(f"  2025-26 dow x news -> rday (top hits):")
for _, dw, col, ra, ta, r25, r26 in sorted(hits, reverse=True)[:20]:
    print(f"    dow={dw} {col:12s}: all={ra:+.3f}(t={ta:+.2f})  2025={r25:+.3f}  2026={r26:+.3f}")

# Also check rday[d] ~ dow x r_h? Check ALL (dow, cat, win, p/n) -> r08, r09_13, r14_19 in 2025-26!
hits_h = []
for dw in range(5):
    sub25 = g25[g25.dow == dw]
    for tgt_name, y_s in [("r08", sub25.r0.values), ("r09_13", sub25[[f"r{j}" for j in range(1,6)]].sum(axis=1).values), ("r14_19", sub25[[f"r{j}" for j in range(6,12)]].sum(axis=1).values)]:
        for col in [c for c in df.columns if c.endswith(("_p","_n","_s","_c"))]:
            x = sub25[col].values
            if x.std() == 0: continue
            ra = np.corrcoef(x, y_s)[0, 1]
            ta = ra * np.sqrt(len(x))
            if abs(ta) > 3.2:
                m25 = sub25.year == 2025; m26 = sub25.year == 2026
                r25 = np.corrcoef(x[m25], y_s[m25])[0, 1] if x[m25].std()>0 else 0
                r26 = np.corrcoef(x[m26], y_s[m26])[0, 1] if x[m26].std()>0 else 0
                hits_h.append((abs(ta), dw, col, tgt_name, ra, ta, r25, r26))
print("  2025-26 dow x news -> sub-day |t|>3.2:")
for _, dw, col, tn, ra, ta, r25, r26 in sorted(hits_h, reverse=True)[:15]:
    print(f"    dow={dw} {col:12s}->{tn:6s}: all={ra:+.3f}(t={ta:+.2f}) 25={r25:+.3f} 26={r26:+.3f}")

print("\n=== 4. EXACT DATE WHEN MON/WED/FRI BOMBS STOPPED! (PRINT EVERY MON M=0, WED P=0, FRI I=0 IN 2024-11..2025-05!) ===")
sub = df[(df.date >= pd.to_datetime("2024-11-01").date()) & (df.date <= pd.to_datetime("2025-05-31").date())]
for _, r in sub.iterrows():
    is_b = (r.dow==0 and r.M==0) or (r.dow==2 and r.P==0) or (r.dow==4 and r.I==0)
    if is_b:
        nm = {0:"MON(M=0)", 2:"WED(P=0)", 4:"FRI(I=0)"}[r.dow]
        print(f"  {r.date} {nm} rday={r.rday*1e4:+6.0f} bps  r0..3={[int(round(r[f'r{j}']*1e4)) for j in range(4)]}")

print("\n=== 5. CHECK `TUE`, `THU`, AND `NON-BOMB` MON/WED/FRI FOR *ACTUAL* 2021-24 `rday` DISTRIBUTION (HOW BIG ARE THE 3 BOMBS?) ===")
for dw, dw_name, col in [(0,"MON","M"), (2,"WED","P"), (4,"FRI","I")]:
    g = g21[(g21.dow == dw) & (g21[col] == 0)]
    g_n = g21[(g21.dow == dw) & (g21[col] == 1)]
    print(f"  2021-24 {dw_name} {col}==0 (n={len(g)}): mean={g.rday.mean()*1e4:+6.1f}, sd={g.rday.std()*1e4:5.1f} | frac >0: {(g.rday>0).mean():.2f}")
    # Notice: what if ~20% are true bombs with NO planted headline, and ~5% of true bombs got a fake Poisson(0.05) headline?!
    print(f"    Extreme days in {dw_name} {col}==1 (|rday|>300bps): n={len(g_n[g_n.rday.abs()>0.03])} -> {np.round(g_n[g_n.rday.abs()>0.03].rday.values*1e4,0).astype(int).tolist()}")
    print(f"    Normal-looking days in {dw_name} {col}==0 (|rday|<150bps): n={len(g[g.rday.abs()<0.015])}/{len(g)}")
    # Check intraday news / pre_open pos / after_close neg on the normal-looking ones!
    print(f"    On {dw_name} {col}==0, mean(rday) if r_prev < 0: {g[g.rday.shift(1)<0].rday.mean()*1e4 if False else 'n/a'} | check correlation with r0:")
    print(f"      corr(r0, r1..11) on {dw_name} {col}==0: {np.corrcoef(g.r0, g[[f'r{j}' for j in range(1,12)]].sum(axis=1))[0,1]:+.3f}")
    print(f"      corr(r0, r1..11) on {dw_name} {col}==1: {np.corrcoef(g_n.r0, g_n[[f'r{j}' for j in range(1,12)]].sum(axis=1))[0,1]:+.3f}")
