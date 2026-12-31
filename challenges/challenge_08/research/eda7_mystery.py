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
    "rday": h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0,
    "r08": h["ret"].values[d_idx],
    "r09_19": h["close"].values[d_idx + 11] / h["open"].values[d_idx + 1] - 1.0,
    "r_next": np.append((h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0)[1:], np.nan),
    "r_prev": np.insert((h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0)[:-1], 0, np.nan),
    "r_prev2": np.insert((h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0)[:-2], 0, [np.nan, np.nan]),
}
for j in range(12):
    cols[f"r{j}"] = h["ret"].values[d_idx + j]
for c in ["INVENTORIES", "MACRO", "PRODUCTION", "ENERGY_COSTS"]:
    sub = n_in[n_in["category"] == c]
    for w in ["after_close", "pre_open", "intraday"]:
        sw = sub[sub["window"] == w]
        t = f"{c[:3]}_{w[:3]}"
        cols[f"{t}_p"] = sw.groupby("d")["pos"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{t}_n"] = sw.groupby("d")["neg"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{t}_c"] = cols[f"{t}_p"] + cols[f"{t}_n"]
        cols[f"{t}_s"] = cols[f"{t}_p"] - cols[f"{t}_n"]
df = pd.DataFrame(cols)
df["I"] = (df["INV_pre_n"] >= 1).astype(int)
df["M"] = (df["MAC_pre_n"] >= 1).astype(int)
df["P"] = (df["PRO_aft_p"] >= 1).astype(int)

g21 = df[(df["year"] >= 2021) & (df["year"] <= 2024)].copy()
g25 = df[df["year"] >= 2025].copy()

print("=== 1. DISTRIBUTION OF rday (bps) & SAME-DAY OFF-DIAG CORR BY (I, M, P) ===")
for lbl, g in [("2021-2024", g21), ("2025-2026", g25)]:
    print(f"\n--- {lbl} ---")
    for name, m in [
        ("ALL", np.ones(len(g), bool)),
        ("111", (g.I==1)&(g.M==1)&(g.P==1)),
        ("I==0", g.I==0),
        ("M==0", g.M==0),
        ("P==0", g.P==0),
        ("011", (g.I==0)&(g.M==1)&(g.P==1)),
        ("101", (g.I==1)&(g.M==0)&(g.P==1)),
        ("110", (g.I==1)&(g.M==1)&(g.P==0)),
        ("100", (g.I==1)&(g.M==0)&(g.P==0)),
        ("010", (g.I==0)&(g.M==1)&(g.P==0)),
        ("001", (g.I==0)&(g.M==0)&(g.P==1)),
        ("not111", ~((g.I==1)&(g.M==1)&(g.P==1))),
    ]:
        gg = g[m]
        if len(gg) < 10: continue
        R = gg[[f"r{j}" for j in range(12)]].values
        C = np.corrcoef(R.T)
        off = C[np.triu_indices(12, k=1)].mean()
        r = gg["rday"].values * 1e4
        qs = np.quantile(r, [0.05, 0.25, 0.5, 0.75, 0.95])
        print(f"  {name:6s} n={len(gg):4d} mean={r.mean():+6.1f} sd={r.std():5.1f} skew={stats.skew(r):+.2f} kurt={stats.kurtosis(r):+.2f} offC={off:+.3f} q={np.round(qs,0).astype(int).tolist()}")

print("\n=== 2. HUGE CHECK: IN 2021-24, WHAT IS P(BIG UP / BIG DOWN) GIVEN (I, M, P, ENE) & EXACT QUANTILES ===")
print("Percentiles of rday (bps) in 2021-24 vs 2025-26:")
for lbl, g in [("2021-24", g21), ("2025-26", g25)]:
    r = g["rday"].values * 1e4
    print(f"  {lbl}: min={r.min():+.0f} p5={np.percentile(r,5):+.0f} p10={np.percentile(r,10):+.0f} p25={np.percentile(r,25):+.0f} p50={np.percentile(r,50):+.0f} p75={np.percentile(r,75):+.0f} p90={np.percentile(r,90):+.0f} p95={np.percentile(r,95):+.0f} max={r.max():+.0f}")

print("\n=== 3. CHECK *BIG MOVE* DAYS (|rday| > 300 bps) IN 2021-24 vs 2025-26! ===")
for lbl, g in [("2021-24", g21), ("2025-26", g25)]:
    big_u = g[g["rday"] > 0.03]
    big_d = g[g["rday"] < -0.03]
    print(f"\n  {lbl}: big_up (n={len(big_u)}): mean I={big_u.I.mean():.2f} M={big_u.M.mean():.2f} P={big_u.P.mean():.2f} | "
          f"INV_pre_n={big_u.INV_pre_n.mean():.2f} MAC_pre_n={big_u.MAC_pre_n.mean():.2f} PRO_aft_p={big_u.PRO_aft_p.mean():.2f} ENE_pre_n={big_u.ENE_pre_n.mean():.2f}")
    print(f"  {lbl}: big_dn (n={len(big_d)}): mean I={big_d.I.mean():.2f} M={big_d.M.mean():.2f} P={big_d.P.mean():.2f} | "
          f"INV_pre_n={big_d.INV_pre_n.mean():.2f} MAC_pre_n={big_d.MAC_pre_n.mean():.2f} PRO_aft_p={big_d.PRO_aft_p.mean():.2f} ENE_pre_n={big_d.ENE_pre_n.mean():.2f}")
    mid = g[g["rday"].abs() < 0.015]
    print(f"  {lbl}: quiet  (n={len(mid)}): mean I={mid.I.mean():.2f} M={mid.M.mean():.2f} P={mid.P.mean():.2f} | "
          f"INV_pre_n={mid.INV_pre_n.mean():.2f} MAC_pre_n={mid.MAC_pre_n.mean():.2f} PRO_aft_p={mid.PRO_aft_p.mean():.2f} ENE_pre_n={mid.ENE_pre_n.mean():.2f}")

print("\n=== 4. INTRADAY CONTINUATION: corr(r0..k, r_{k+1}..11) FOR 111 vs I==0/M==0/P==0 vs 2025-26! ===")
for lbl, g in [("2021-24 ALL", g21), ("2021-24 111", g21[(g21.I==1)&(g21.M==1)&(g21.P==1)]), ("2021-24 not111", g21[~((g21.I==1)&(g21.M==1)&(g21.P==1))]), ("2025-26 ALL", g25)]:
    R = g[[f"r{j}" for j in range(12)]].values
    parts = []
    for k in [1, 2, 3, 4, 6]:
        p = R[:, :k].sum(axis=1)
        f = R[:, k:].sum(axis=1)
        c = np.corrcoef(p, f)[0, 1]
        parts.append(f"k={k}:{c:+.3f}")
    print(f"  {lbl:16s} (n={len(g):4d}): " + " ".join(parts))

print("\n=== 5. *CHECK* IF `INV_pre_n`, `MAC_pre_n`, `PRO_aft_p` ARE CORRELATED WITH *DAILY* `std` OR *EXTREME* `rday`! (PRINT 20 BIGGEST DAYS 2021-24 AND 2025-26!) ===")
for lbl, g in [("2021-24", g21), ("2025-26", g25)]:
    print(f"\n  {lbl} Top 10 UP days:")
    cols_show = ["date","rday","r08","r_prev","r_next","INV_aft_n","INV_pre_p","INV_pre_n","MAC_aft_n","MAC_pre_p","MAC_pre_n","PRO_aft_p","PRO_aft_n","PRO_pre_p","ENE_pre_p","ENE_pre_n"]
    top_u = g.sort_values("rday", ascending=False).head(10)[cols_show].copy()
    top_u["rday"] = (top_u["rday"]*1e4).round(0).astype(int)
    top_u["r08"] = (top_u["r08"]*1e4).round(0).astype(int)
    top_u["r_prev"] = (top_u["r_prev"]*1e4).round(0)
    top_u["r_next"] = (top_u["r_next"]*1e4).round(0)
    print(top_u.to_string(index=False))
    print(f"  {lbl} Top 10 DOWN days:")
    top_d = g.sort_values("rday", ascending=True).head(10)[cols_show].copy()
    top_d["rday"] = (top_d["rday"]*1e4).round(0).astype(int)
    top_d["r08"] = (top_d["r08"]*1e4).round(0).astype(int)
    top_d["r_prev"] = (top_d["r_prev"]*1e4).round(0)
    top_d["r_next"] = (top_d["r_next"]*1e4).round(0)
    print(top_d.to_string(index=False))

print("\n=== 6. CHECK EXACT DAY-BY-DAY CHANGEPOINT IN `offC`, `mom`, `dstd`, `I/M/P` AROUND 2024-11..2025-05 AND 2021-2026! ===")
# Compute rolling 40-day mean of (rday * (-I + M + P)) and rolling 40-day same-day off-diag corr and rolling 40-day p6->r1
df["sc"] = (1 - df["I"]) - (1 - df["M"]) - (1 - df["P"])  # = -I + M + P - 1
df["sc_r"] = df["sc"] * df["rday"] * 1e4
print("Check 2024-11-01 to 2025-03-31 big |rday| > 200bps days:")
sub_tr = df[(df["date"] >= pd.to_datetime("2024-10-01").date()) & (df["date"] <= pd.to_datetime("2025-04-30").date()) & (df["rday"].abs() > 0.02)]
for _, r in sub_tr.iterrows():
    print(f"  {r['date']} rday={r['rday']*1e4:+6.0f} I={r['I']} M={r['M']} P={r['P']} r_prev={r['r_prev']*1e4:+6.0f} r_next={r['r_next']*1e4:+6.0f}")

print("\n=== 7. CHECK *EXACT* `PRO_aft_p` + `MAC_pre_n` + `INV_pre_n` HOURLY PROFILE! ===")
# Regress each hourly return r0..r11 on (I==0, M==0, P==0, ENE_pre_n==1) in 2021-24!
X = np.column_stack([np.ones(len(g21)), 1-g21["I"].values, 1-g21["M"].values, 1-g21["P"].values, (g21["ENE_pre_n"]>=1).values])
print("OLS coefs (bps) per hour (2021-24) on [const, I==0, M==0, P==0, ENE_pre_n>=1]:")
print(f"{'hr':>3s} {'const':>7s} {'I==0':>7s} {'M==0':>7s} {'P==0':>7s} {'ENE>=1':>7s} {'R2':>6s}")
for j in range(12):
    y = g21[f"r{j}"].values * 1e4
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ b
    r2 = 1 - np.var(res) / np.var(y)
    print(f"{8+j:3d} {b[0]:+7.1f} {b[1]:+7.1f} {b[2]:+7.1f} {b[3]:+7.1f} {b[4]:+7.1f} {r2:6.4f}")

print("\nOLS coefs (bps) per hour (2025-26) on [const, I==0, M==0, P==0, ENE_pre_n>=1]:")
X25 = np.column_stack([np.ones(len(g25)), 1-g25["I"].values, 1-g25["M"].values, 1-g25["P"].values, (g25["ENE_pre_n"]>=1).values])
print(f"{'hr':>3s} {'const':>7s} {'I==0':>7s} {'M==0':>7s} {'P==0':>7s} {'ENE>=1':>7s} {'R2':>6s}")
for j in range(12):
    y = g25[f"r{j}"].values * 1e4
    b = np.linalg.lstsq(X25, y, rcond=None)[0]
    res = y - X25 @ b
    r2 = 1 - np.var(res) / np.var(y)
    print(f"{8+j:3d} {b[0]:+7.1f} {b[1]:+7.1f} {b[2]:+7.1f} {b[3]:+7.1f} {b[4]:+7.1f} {r2:6.4f}")

print("\n=== 8. CHECK *HOW* `111` DIFFERS FROM `not111`! CHECK `rday` MEAN FOR `I==0` & `P==1` vs `I==1` & `P==0` + `r_prev` + `r08`! ===")
# Check `rday` correlation with `r_prev`, `r_prev2`, `p` in `111` vs `not111`!
for name, m in [("21-24 ALL", np.ones(len(g21), bool)), ("21-24 111", (g21.I==1)&(g21.M==1)&(g21.P==1)), ("21-24 not111", ~((g21.I==1)&(g21.M==1)&(g21.P==1)))]:
    gg = g21[m].dropna(subset=["r_prev","r_prev2"])
    c1 = np.corrcoef(gg["r_prev"], gg["rday"])[0, 1]
    c2 = np.corrcoef(gg["r_prev2"], gg["rday"])[0, 1]
    print(f"  {name:14s} (n={len(gg):4d}): r(prev,day)={c1:+.3f}, r(prev2,day)={c2:+.3f}")

# Check `I`, `M`, `P` autocorrelation across days!
print("\n=== 9. CHECK IF (I, M, P) OR `big_up`/`big_dn` ARE AUTOCORRELATED OR PREDICTED BY `r_prev`! ===")
for col in ["I", "M", "P", "INV_pre_n", "MAC_pre_n", "PRO_aft_p", "ENE_pre_n"]:
    x = g21[col].values
    rp = g21["r_prev"].values
    ok = np.isfinite(rp)
    ac1 = np.corrcoef(x[:-1], x[1:])[0, 1]
    ac2 = np.corrcoef(x[:-2], x[2:])[0, 1]
    crp = np.corrcoef(x[ok], rp[ok])[0, 1]
    print(f"  {col:10s}: AC1={ac1:+.3f} AC2={ac2:+.3f} corr(r_prev)={crp:+.3f} (t={crp*np.sqrt(ok.sum()):+.2f})")

print("\n=== 10. CHECK *ALL* `I=0 / M=0 / P=0` vs *ALL* `r_prev` IN `2021-2024` AND `2025-2026`! ===")
for lbl, g in [("2021-24", g21), ("2025-26", g25)]:
    print(f"\n  {lbl} mean(rday) conditioned on `r_prev` sign AND `I, M, P`:")
    gg = g.dropna(subset=["r_prev"]).copy()
    print(gg.groupby(pd.qcut(gg["r_prev"], 5))[["rday","r_next","I","M","P","ENE_pre_n"]].mean().round(4).to_string())
