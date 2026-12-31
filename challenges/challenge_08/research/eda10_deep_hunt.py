import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

BASE = Path(__file__).resolve().parent.parent
h = pd.read_csv(BASE / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).sort_values("timestamp").reset_index(drop=True)
n = pd.read_csv(BASE / "news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)

h["ret"] = h["close"] / h["open"] - 1.0
h["lret"] = np.log(h["close"] / h["open"])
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
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)
n_in["pos"] = (n_in["sentiment"] == "positive").astype(float)
n_in["neg"] = (n_in["sentiment"] == "negative").astype(float)
n_in["val"] = n_in["sgn"] * n_in["strength"]
n_in["year"] = n_in["timestamp"].dt.year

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
    "r_cc": np.insert((h["close"].values[d_idx[1:] + 11] / h["close"].values[d_idx[:-1] + 11] - 1.0), 0, np.nan),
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
        cols[f"{t}_v"] = sw.groupby("d")["val"].sum().reindex(range(n_days), fill_value=0).values
df = pd.DataFrame(cols)
df["I"] = (df["INV_pre_n"] >= 1).astype(int)
df["M"] = (df["MAC_pre_n"] >= 1).astype(int)
df["P"] = (df["PRO_aft_p"] >= 1).astype(int)

print("=== 1. SHOCK CHECK: 4-DAY CYCLE / EVEN-LAG OSCILLATION IN DAILY ACF (1..30) BY YEAR! ===")
for yr in range(2021, 2027):
    rd = df[df["year"] == yr]["rday"].values
    print(f"  {yr}: " + " ".join(f"L{l}:{np.corrcoef(rd[:-l], rd[l:])[0,1]:+.2f}" for l in [1,2,3,4,5,6,7,8,9,10,12,14,16]))
print("  21-24:" + " ".join(f"L{l}:{np.corrcoef(df[df.year.between(2021,2024)].rday.values[:-l], df[df.year.between(2021,2024)].rday.values[l:])[0,1]:+.3f}" for l in [1,2,3,4,5,6,7,8,9,10,12,14,16,20,24]))
print("  25-26:" + " ".join(f"L{l}:{np.corrcoef(df[df.year>=2025].rday.values[:-l], df[df.year>=2025].rday.values[l:])[0,1]:+.3f}" for l in [1,2,3,4,5,6,7,8,9,10,12,14,16,20,24]))

# Exact Ljung-Box & PACF on 2025-26 daily returns!
for lbl, rd in [("2021-24", df[df.year.between(2021,2024)].rday.values), ("2025-26", df[df.year>=2025].rday.values), ("2025", df[df.year==2025].rday.values), ("2026", df[df.year==2026].rday.values), ("ALL", df.rday.values)]:
    P = 12
    X = np.column_stack([np.ones(len(rd)-P)] + [rd[P-k:len(rd)-k] for k in range(1, P+1)])
    y = rd[P:]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ b
    se = np.sqrt(np.diag(np.sum(res**2)/(len(y)-P-1) * np.linalg.inv(X.T @ X)))
    print(f"  PACF/AR(12) {lbl:7s} (R2={1-np.var(res)/np.var(y):.4f}): " + " ".join(f"L{k}:{b[k]:+.2f}({b[k]/se[k]:+.1f})" for k in range(1, P+1)))

# FFT of daily returns separately for 2021-24 and 2025-26!
print("\n  Daily FFT top 8 peaks (2021-24 vs 2025-26):")
for lbl, rd in [("2021-24", df[df.year.between(2021,2024)].rday.values), ("2025-26", df[df.year>=2025].rday.values), ("ALL", df.rday.values)]:
    a = rd - rd.mean()
    fft = np.abs(np.fft.rfft(a))**2
    freqs = np.fft.rfftfreq(len(a), d=1.0)
    fft[0] = 0
    mp = fft[1:].mean()
    top = np.argsort(fft)[-8:][::-1]
    print(f"    {lbl:7s}: " + "  ".join(f"T={1/freqs[i]:.2f}d({fft[i]/mp:.1f}x)" for i in top))

# Check FFT power specifically at T=4.0 days, 3.8 days, 5.0 days, 2.0 days!
for lbl, rd in [("2021-24", df[df.year.between(2021,2024)].rday.values), ("2025-26", df[df.year>=2025].rday.values), ("ALL", df.rday.values)]:
    a = rd - rd.mean()
    fft = np.abs(np.fft.rfft(a))**2
    freqs = np.fft.rfftfreq(len(a), d=1.0)
    mp = fft[1:].mean()
    # band power in [0.22, 0.28] (T=3.57..4.55d) vs [0.17, 0.22] vs [0.45, 0.50]
    m4 = (freqs >= 0.22) & (freqs <= 0.28)
    m3 = (freqs >= 0.30) & (freqs <= 0.36)
    m2 = (freqs >= 0.44) & (freqs <= 0.50)
    m5 = (freqs >= 0.17) & (freqs <= 0.22)
    mlo = (freqs >= 0.01) & (freqs <= 0.10)
    print(f"    {lbl:7s} band power/mean: low(10-100d)={fft[mlo].mean()/mp:.2f} T~5d={fft[m5].mean()/mp:.2f} T~4d={fft[m4].mean()/mp:.2f} T~3d={fft[m3].mean()/mp:.2f} T~2d={fft[m2].mean()/mp:.2f}")

# Check exact L2 vs L4 vs L6 vs L8 in 2025-26 quarter by quarter!
print("\n  Check 4-day cycle phase! Daily return by (day_index % 4) and (day_index % 5) and (day_index % 3) and (day_index % 2):")
for per in [2, 3, 4, 5, 6, 7, 10, 20]:
    for lbl, m in [("21-24", df.year.between(2021,2024)), ("25-26", df.year>=2025)]:
        g = df[m]
        means = [g.loc[g.index % per == r, "rday"].mean()*1e4 for r in range(per)]
        f_stat, p_val = stats.f_oneway(*[g.loc[g.index % per == r, "rday"].values for r in range(per)])
        if p_val < 0.10 or per in [2, 4, 5]:
            print(f"    mod {per:2d} {lbl}: p={p_val:.4f} F={f_stat:.2f} means={[round(x,1) for x in means]}")

print("\n=== 2. CHECK *HOURLY* ROLLING 12h PAST RETURN -> NEXT 12h RETURN (LAG 0..60h!) ===")
r = h["ret"].values
N = len(h)
p12 = pd.Series(r).rolling(12).sum().values
for lbl, yr_m in [("2021-24", h["year"].between(2021, 2024).values), ("2025-26", (h["year"] >= 2025).values), ("ALL", (h["year"] >= 2021).values)]:
    print(f"  {lbl}: corr(cum_ret[t-11..t], cum_ret[t+lag..t+lag+11]):")
    parts = []
    for lag in [1, 6, 12, 13, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96]:
        f12 = pd.Series(r).rolling(12).sum().shift(-(lag + 11)).values
        ok = yr_m & np.isfinite(p12) & np.isfinite(f12)
        c = np.corrcoef(p12[ok], f12[ok])[0, 1]
        parts.append(f"+{lag}:{c:+.3f}")
    print("   ", " ".join(parts))

print("\n=== 3. CHECK `r_d2` VS `r_24h_ago` ON *ALL* HOURS (IS IT EXACTLY 24-36 HOURS OR CALENDAR DAY?) ===")
# Test exact predictor: past_ret[t-k_end .. t-k_start] predicting next_r12 (at EVERY hour!)
for lbl, yr_m in [("2021-24", h["year"].between(2021, 2024).values), ("2025-26", (h["year"] >= 2025).values)]:
    f12 = pd.Series(r).rolling(12).sum().shift(-11).values  # ret[t..t+11]
    print(f"  {lbl} corr(ret[t-b..t-a], ret[t..t+11]) at h=08 vs h=14 vs ALL:")
    for a, b in [(1,12), (13,24), (19,30), (25,36), (31,42), (37,48)]:
        past = pd.Series(r).rolling(b - a + 1).sum().shift(a).values
        m_all = yr_m & np.isfinite(past) & np.isfinite(f12)
        m_8 = m_all & (h["hour"].values == 8)
        m_14 = m_all & (h["hour"].values == 14)
        print(f"    lag[{a:2d}..{b:2d}]: ALL={np.corrcoef(past[m_all],f12[m_all])[0,1]:+.3f}  h08={np.corrcoef(past[m_8],f12[m_8])[0,1]:+.3f}  h14={np.corrcoef(past[m_14],f12[m_14])[0,1]:+.3f}")

print("\n=== 4. *EXHAUSTIVE* 2025-2026 HIDDEN-MECHANISM HUNT ===")
# (a) Check news strength x sentiment in 2025-26 AND 2021-24 (all 9 cat x 3 win x 2 sent)!
print("  (a) News strength -> rday (controlling for count==1) |t|>2.2 in EITHER era:")
for c in cats:
    for w in ["after_close","pre_open","intraday"]:
        for s in ["positive","negative"]:
            sub = n_in[(n_in.category==c)&(n_in.window==w)&(n_in.sentiment==s)].copy()
            sub["rday"] = df["rday"].values[sub["d"].values]
            for lbl, m in [("21-24", sub.year.between(2021,2024)), ("25-26", sub.year>=2025)]:
                ss = sub[m]
                if len(ss) < 40: continue
                r_c = np.corrcoef(ss["strength"], ss["rday"])[0, 1]
                t_c = r_c * np.sqrt(len(ss))
                if abs(t_c) > 2.4:
                    print(f"    {lbl} {c:17s} {w:11s} {s:8s} n={len(ss):4d}: corr(str,rday)={r_c:+.3f}(t={t_c:+.2f})")

# (b) Check publication MINUTE (0..59) and SECOND patterns / mod patterns in news!
print("  (b) News minute_of_hour bins (0-14,15-29,30-44,45-59) -> signed ret0 & rday (2025-26):")
n_in["min_q"] = n_in["timestamp"].dt.minute // 15
n_in["r0"] = h["ret"].values[n_in["t_idx"].values]
n_in["rday"] = df["rday"].values[n_in["d"].values]
n_25 = n_in[n_in["year"] >= 2025]
for mq in range(4):
    ss = n_25[n_25["min_q"] == mq]
    print(f"    min_q={mq}: n={len(ss)} sgn*r0={(ss.sgn*ss.r0).mean()*1e4:+.2f} sgn*rday={(ss.sgn*ss.rday).mean()*1e4:+.2f}")
# Check minute % 5, minute == 0, minute >= 50, minute <= 5
for lbl, m in [("min==0", n_25.timestamp.dt.minute==0), ("min%5==0", n_25.timestamp.dt.minute%5==0), ("min%10==0", n_25.timestamp.dt.minute%10==0), ("min<5", n_25.timestamp.dt.minute<5), ("min>=55", n_25.timestamp.dt.minute>=55)]:
    ss = n_25[m]
    print(f"    {lbl:10s}: n={len(ss):4d} r0={ss.r0.mean()*1e4:+.2f} sgn*r0={(ss.sgn*ss.r0).mean()*1e4:+.2f} sgn*rday={(ss.sgn*ss.rday).mean()*1e4:+.2f}")

# (c) Check news duplicate timestamps & bursts in 2025-26!
n_25_dup = n_25[n_25["timestamp"].duplicated(keep=False)]
print(f"  (c) 2025-26 dup timestamps: n={len(n_25_dup)} sgn*r0={(n_25_dup.sgn*n_25_dup.r0).mean()*1e4:+.2f} sgn*rday={(n_25_dup.sgn*n_25_dup.rday).mean()*1e4:+.2f}")

# (d) Check ALL pairwise interactions of big4 + oth5 + r_prev + r_prev2 + vol in 2025-26 (AND check if they match 2025 vs 2026 separately!)
print("  (d) Pairwise interactions in 2025-26 verified across BOTH 2025 AND 2026 (|t25|>1.8 & |t26|>1.8 same sign):")
g25 = df[df["year"] >= 2025].copy()
g25["rp1"] = g25["rday"].shift(1)
g25["rp2"] = g25["rday"].shift(2)
g25["r08"] = g25["r0"]
g25["r09_19"] = h["close"].values[d_idx[g25.index] + 11] / h["open"].values[d_idx[g25.index] + 1] - 1.0
g25["abs_rp1"] = g25["rp1"].abs()
g25["vol5"] = g25["rday"].shift(1).rolling(5).std()
g25 = g25.dropna(subset=["rp1","rp2","vol5"])
# Candidate pre-open features
pc = [f"{c[:3]}_{w}_s" for c in cats for w in ["aft","pre"]] + [f"{c[:3]}_{w}_c" for c in ["INVENTORIES","MACRO","PRODUCTION","ENERGY_COSTS"] for w in ["aft","pre"]] + ["rp1","rp2","dow","abs_rp1","vol5"]
m25 = g25["year"].values == 2025
m26 = g25["year"].values == 2026
y_rd = g25["rday"].values
pairs_found = []
for i in range(len(pc)):
    xi = g25[pc[i]].values
    xi = (xi - xi.mean()) / (xi.std() + 1e-12)
    for j in range(i + 1, len(pc)):
        xj = g25[pc[j]].values
        xj = (xj - xj.mean()) / (xj.std() + 1e-12)
        z = xi * xj
        if z[m25].std() == 0 or z[m26].std() == 0: continue
        c25 = np.corrcoef(z[m25], y_rd[m25])[0, 1]
        c26 = np.corrcoef(z[m26], y_rd[m26])[0, 1]
        t25 = c25 * np.sqrt(m25.sum())
        t26 = c26 * np.sqrt(m26.sum())
        if c25 * c26 > 0 and abs(t25) > 2.0 and abs(t26) > 2.0:
            c21 = np.corrcoef(
                ((df.loc[df.year.between(2021,2024), pc[i]] if pc[i] in df.columns else 0)),
                df.loc[df.year.between(2021,2024), "rday"]
            )[0,1] if False else 0
            pairs_found.append((abs(t25)+abs(t26), pc[i], pc[j], c25, t25, c26, t26))
print(f"    Tested {len(pc)*(len(pc)-1)//2} pairs; consistent |t|>2.0 in BOTH 2025 & 2026: {len(pairs_found)}")
for _, a, b, c25, t25, c26, t26 in sorted(pairs_found, reverse=True)[:15]:
    print(f"      {a} x {b}: 2025={c25:+.3f}({t25:+.2f})  2026={c26:+.3f}({t26:+.2f})")

print("\n=== 5. DE-CLUSTERED CHECK OF BB_z20, RSI14, RSI6, CONSEC UP/DN IN 2025-26 & 2021-24 (NON-OVERLAPPING 12h TRADES!) ===")
c_arr = h["close"].values
s_c = pd.Series(c_arr)
bb_z20 = ((s_c - s_c.rolling(20).mean()) / s_c.rolling(20).std(ddof=0)).values
delta = s_c.diff()
def calc_rsi(n_len):
    g = delta.clip(lower=0).ewm(alpha=1/n_len, adjust=False).mean()
    lo = (-delta.clip(upper=0)).ewm(alpha=1/n_len, adjust=False).mean()
    return (100 - 100 / (1 + g / lo.replace(0, np.nan))).values
rsi14 = calc_rsi(14)
rsi6 = calc_rsi(6)
consec_up = np.zeros(N, int)
consec_dn = np.zeros(N, int)
for i in range(1, N):
    if r[i] > 0: consec_up[i] = consec_up[i-1] + 1
    elif r[i] < 0: consec_dn[i] = consec_dn[i-1] + 1

def test_nonoverlap(cond, label, hold=12, dirn=1, cost_bps=5.0):
    for lbl, yr_m in [("21-24", h["year"].between(2021,2024).values), ("25-26", (h["year"]>=2025).values)]:
        trades = []
        i = 30
        while i < N - hold - 1:
            if yr_m[i] and cond[i]:
                entry = c_arr[i]  # open of i+1
                exit_p = c_arr[i + hold]
                ret = dirn * (exit_p / entry - 1.0) * 1e4 - cost_bps
                trades.append(ret)
                i += hold  # strictly non-overlapping!
            else:
                i += 1
        arr = np.array(trades)
        if len(arr) > 5:
            t = arr.mean() / arr.std(ddof=1) * np.sqrt(len(arr))
            print(f"  {lbl} {label:18s}: n={len(arr):4d} net={arr.mean():+6.1f}bps gross={arr.mean()+cost_bps:+6.1f}bps sd={arr.std():5.1f} t_net={t:+5.2f} hit={(arr>0).mean():.2f}")

for label, cond in [
    ("BB_z20 > +2.0", bb_z20 > 2.0),
    ("BB_z20 < -2.0", bb_z20 < -2.0),
    ("RSI6 > 80", rsi6 > 80),
    ("RSI6 < 20", rsi6 < 20),
    ("RSI14 > 70", rsi14 > 70),
    ("RSI14 < 30", rsi14 < 30),
    ("RSI14 < 25", rsi14 < 25),
    ("ConsecUp >= 4", consec_up >= 4),
    ("ConsecDn >= 4", consec_dn >= 4),
    ("ConsecUp >= 5", consec_up >= 5),
    ("ConsecDn >= 5", consec_dn >= 5),
]:
    test_nonoverlap(cond, label, hold=12, dirn=1, cost_bps=5.0)

print("\n=== 6. MONTE CARLO DICKEY-FULLER TEST FOR PRICE-LEVEL OU (EXACT P-VALUE, 2000 SIMS!) ===")
p_d = df["open"].values
dp = np.diff(p_d)
def df_tstat(x):
    dx = np.diff(x)
    X = np.column_stack([np.ones(len(dx)), x[:-1]])
    b = np.linalg.lstsq(X, dx, rcond=None)[0]
    res = dx - X @ b
    se = np.sqrt(np.diag(np.sum(res**2)/(len(dx)-2) * np.linalg.inv(X.T @ X)))
    return b[1] / se[1]
obs_all = df_tstat(p_d)
obs_21 = df_tstat(p_d[8:1051])
obs_25 = df_tstat(p_d[1051:])
rng = np.random.default_rng(42)
rw_all, rw_25 = [], []
for _ in range(2000):
    sim = np.cumsum(rng.choice(dp, size=len(p_d), replace=True))
    rw_all.append(df_tstat(sim))
    rw_25.append(df_tstat(sim[:515]))
print(f"  ALL obs t={obs_all:.3f}, MC p={(np.array(rw_all)<=obs_all).mean():.4f} (5% crit={np.percentile(rw_all,5):.3f})")
print(f"  21-24 obs t={obs_21:.3f}")
print(f"  25-26 obs t={obs_25:.3f}, MC p={(np.array(rw_25)<=obs_25).mean():.4f} (5% crit={np.percentile(rw_25,5):.3f})")

print("\n=== 7. CHECK `17:00 -> 19:00` RESIDUALIZED (SUBTRACT MEAN OFF-DIAG CORR) & QUARTERLY ===")
g21 = df[df.year.between(2021,2024)]
g25 = df[df.year>=2025]
print(f"  2021-24 raw 17->19: {np.corrcoef(g21.r9, g21.r11)[0,1]:+.3f} vs mean off-diag {np.corrcoef(g21[[f'r{j}' for j in range(12)]].values.T)[np.triu_indices(12,1)].mean():+.3f}")
print(f"  2025-26 raw 17->19: {np.corrcoef(g25.r9, g25.r11)[0,1]:+.3f} vs mean off-diag {np.corrcoef(g25[[f'r{j}' for j in range(12)]].values.T)[np.triu_indices(12,1)].mean():+.3f}")
# Check 19:00 -> 08:00 quarter by quarter & mean bps gross/net
df["r19_p"] = df["r11"].shift(1)
df["d2_r"] = df["rday"].shift(2)
q_19 = []
q_17 = []
q_d2 = []
for q, g in df.groupby("qtr"):
    if len(g) < 30: continue
    m1 = g.r19_p.notna()
    m2 = g.d2_r.notna()
    q_19.append((q, np.corrcoef(g.loc[m1,"r19_p"], g.loc[m1,"r0"])[0,1]))
    q_17.append((q, np.corrcoef(g["r9"], g["r11"])[0,1]))
    q_d2.append((q, np.corrcoef(g.loc[m2,"d2_r"], g.loc[m2,"rday"])[0,1]))
print(f"  Neg quarters 19->08: {sum(v<0 for _,v in q_19)}/{len(q_19)}: " + " ".join(f"{q[2:]}:{v:+.2f}" for q,v in q_19))
print(f"  Pos quarters 17->19: {sum(v>0 for _,v in q_17)}/{len(q_17)}: " + " ".join(f"{q[2:]}:{v:+.2f}" for q,v in q_17))
print(f"  Neg quarters d2->rd: {sum(v<0 for _,v in q_d2)}/{len(q_d2)}: " + " ".join(f"{q[2:]}:{v:+.2f}" for q,v in q_d2))
