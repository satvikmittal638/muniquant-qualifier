import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

BASE = Path(__file__).resolve().parent.parent
h = pd.read_csv(BASE / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).sort_values("timestamp").reset_index(drop=True)
d = pd.read_csv(BASE / "prices_daily.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
h["ret"] = h["close"] / h["open"] - 1.0
h["lret"] = np.log(h["close"] / h["open"])
h["hour"] = h["timestamp"].dt.hour
h["date"] = h["timestamp"].dt.date
h["year"] = h["timestamp"].dt.year
rets = h["ret"].values
N = len(h)

print("=== 1. HOURLY AC BY YEAR (lags 1..12, 18..26, 36) ===")
lags = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18, 20, 22, 24, 27, 36]
hdr = "year  " + " ".join(f"L{l:<3d} " for l in lags)
print(hdr)
for yr in sorted(h["year"].unique()):
    if yr == 2020: continue
    m = h["year"].values == yr
    idx = np.where(m)[0]
    row = []
    for l in lags:
        ok = idx[idx >= l]
        ok = ok[h["year"].values[ok - l] == yr]
        rho = np.corrcoef(rets[ok - l], rets[ok])[0, 1]
        row.append(f"{rho:+.3f}")
    print(f"{yr}  " + " ".join(row))

print("\n=== 2. DAILY AC BY YEAR (lags 1..6) ===")
d["ret"] = d["close"] / d["open"] - 1.0
d["year"] = d["date"].dt.year
for yr in sorted(d["year"].unique()):
    if yr == 2020: continue
    sub = d[d["year"] == yr]["ret"].values
    row = [f"L{l}:{np.corrcoef(sub[:-l], sub[l:])[0,1]:+.3f}" for l in [1,2,3,4,5,6,10,12]]
    print(f"{yr}  " + " ".join(row))

print("\n=== 3. FULL 12x12 CORR: day t hour r -> day t+1 hour c (and same-day r<c) ===")
mat = h.pivot(index="date", columns="hour", values="ret").values  # (1566, 12)
hours = list(range(8, 20))
same_day = np.corrcoef(mat.T)
print("Same-day corr(hour_r, hour_c) * 100:")
print(pd.DataFrame((same_day * 100).round(1), index=hours, columns=hours).to_string())

print("\nNext-day corr(day_t hour_r, day_{t+1} hour_c) * 100:")
cross = np.zeros((12, 12))
for i in range(12):
    for j in range(12):
        cross[i, j] = np.corrcoef(mat[:-1, i], mat[1:, j])[0, 1]
print(pd.DataFrame((cross * 100).round(1), index=hours, columns=hours).to_string())

print("\nDay+2 corr(day_t hour_r, day_{t+2} hour_c) * 100:")
cross2 = np.zeros((12, 12))
for i in range(12):
    for j in range(12):
        cross2[i, j] = np.corrcoef(mat[:-2, i], mat[2:, j])[0, 1]
print(pd.DataFrame((cross2 * 100).round(1), index=hours, columns=hours).to_string())

print("\n=== 4. OLS AR(p) AND PACF (hourly lags 1..48) ===")
P = 48
X = np.column_stack([rets[P - k:N - k] for k in range(1, P + 1)])
y = rets[P:]
beta, _, _, _ = np.linalg.lstsq(np.column_stack([np.ones(len(y)), X]), y, rcond=None)
resid = y - np.column_stack([np.ones(len(y)), X]) @ beta
s2 = np.sum(resid**2) / (len(y) - P - 1)
cov = s2 * np.linalg.inv(np.column_stack([np.ones(len(y)), X]).T @ np.column_stack([np.ones(len(y)), X]))
se = np.sqrt(np.diag(cov))
tstat = beta / se
r2 = 1 - np.var(resid) / np.var(y)
print(f"AR(48) R2={r2:.5f}, adj_R2={1 - (1-r2)*(len(y)-1)/(len(y)-P-1):.5f}, SR_in_sample_1bar={(np.corrcoef(y, y-resid)[0,1])*np.sqrt(2040):.2f}")
for k in range(1, P + 1):
    if abs(tstat[k]) > 1.8 or k <= 12:
        print(f"  lag {k:2d}: beta={beta[k]:+.5f} t={tstat[k]:+.2f}")

# Check AR(48) excluding hour 8, and AR(48) for hour 8 only
h_hr = h["hour"].values[P:]
print("\n=== 5. AR(12) SEPARATELY FOR HOUR 8 vs HOURS 9..19 ===")
for label, mask in [("hour==8", h_hr == 8), ("hour!=8", h_hr != 8), ("hour==9", h_hr == 9), ("hour==14", h_hr == 14), ("hour==19", h_hr == 19)]:
    Xm = X[mask, :12]
    ym = y[mask]
    Xi = np.column_stack([np.ones(len(ym)), Xm])
    bm, _, _, _ = np.linalg.lstsq(Xi, ym, rcond=None)
    rm = ym - Xi @ bm
    s2m = np.sum(rm**2) / (len(ym) - 13)
    sem = np.sqrt(np.diag(s2m * np.linalg.inv(Xi.T @ Xi)))
    tm = bm / sem
    r2m = 1 - np.var(rm) / np.var(ym)
    print(f"  {label:8s} (n={len(ym):5d}, R2={r2m:.5f}): " + " ".join(f"L{k}:{bm[k]:+.3f}({tm[k]:+.1f})" for k in range(1, 13)))

print("\n=== 6. CHECK DAY-LEVEL NONLINEARITY: ret[t] vs ret[t-lag] by |ret[t-lag]| quintile ===")
for lag in [1, 2, 3, 6, 12, 24]:
    r0 = rets[:-lag]
    r1 = rets[lag:]
    qs = pd.qcut(r0, 10, labels=False)
    means = [r1[qs == q].mean() * 1e4 for q in range(10)]
    print(f"  lag {lag:2d} next mean bps by decile(r0): " + " ".join(f"{v:+.1f}" for v in means))

print("\n=== 7. CHECK RETURN vs CUMULATIVE PAST RETURN (k=1..240) FOR HORIZONS h=1, 3, 6, 12, 24, 48 ===")
df_c = pd.DataFrame(index=h.index)
for k in [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 36, 48, 60, 72, 120, 240, 480]:
    past = h["close"] / h["close"].shift(k) - 1.0
    parts = []
    for fh in [1, 3, 6, 12, 24, 48]:
        fwd = h["close"].shift(-fh) / h["close"] - 1.0
        ok = past.notna() & fwd.notna()
        rho = np.corrcoef(past[ok], fwd[ok])[0, 1]
        t = rho * np.sqrt(ok.sum())
        parts.append(f"f{fh}:{rho:+.3f}({t:+.1f})")
    print(f"  past {k:3d}h: " + " ".join(parts))

print("\n=== 8. CHECK VARIANCE RATIO & AUTOCORR BY PRICE LEVEL, VOL REGIME, DAY OF WEEK ===")
h["vol24"] = h["ret"].rolling(24).std()
h["vol_hi"] = h["vol24"] > h["vol24"].median()
for label, m in [("low_vol", (~h["vol_hi"]).values), ("high_vol", h["vol_hi"].values)]:
    ok = np.where(m & (np.arange(N) >= 24))[0]
    row = [f"L{l}:{np.corrcoef(rets[ok-l], rets[ok])[0,1]:+.3f}" for l in [1,2,3,6,12,20,24]]
    print(f"  {label:8s}: " + " ".join(row))

# FFT of hourly & daily returns
print("\n=== 9. TOP FFT PEAKS (hourly returns & daily returns) ===")
for name, arr, unit in [("hourly", rets - rets.mean(), "bars"), ("daily", dr := d["ret"].values - d["ret"].mean(), "days")]:
    fft = np.abs(np.fft.rfft(arr))**2
    freqs = np.fft.rfftfreq(len(arr), d=1.0)
    fft[0] = 0
    top = np.argsort(fft)[-15:][::-1]
    mean_p = fft[1:].mean()
    print(f"  {name} (mean power={mean_p:.4g}):")
    for idx in top:
        per = 1.0 / freqs[idx] if freqs[idx] > 0 else np.inf
        print(f"    period={per:7.2f} {unit}, power/mean={fft[idx]/mean_p:5.2f}")

# Check rolling volatility / regime breaks!
print("\n=== 10. CHECK HALF-YEARLY VOL, RETURN, AND LAG-1..6 SUM AC (momentum strength over time) ===")
h["hy"] = h["year"].astype(str) + np.where(h["timestamp"].dt.month <= 6, "H1", "H2")
for hy, g in h.groupby("hy"):
    if len(g) < 500: continue
    r = g["ret"].values
    past6 = pd.Series(r).rolling(6).sum().shift(1).values
    ok = ~np.isnan(past6)
    rho1 = np.corrcoef(r[:-1], r[1:])[0, 1]
    rho6_1 = np.corrcoef(past6[ok], r[ok])[0, 1]
    fwd12 = pd.Series(r).rolling(12).sum().shift(-11).values
    ok2 = ~np.isnan(past6) & ~np.isnan(fwd12)
    rho6_12 = np.corrcoef(past6[ok2], fwd12[ok2])[0, 1]
    past24 = pd.Series(r).rolling(24).sum().shift(1).values
    ok3 = ~np.isnan(past24) & ~np.isnan(fwd12)
    rho24_12 = np.corrcoef(past24[ok3], fwd12[ok3])[0, 1]
    print(f"  {hy}: n={len(g):4d} mean={r.mean()*1e4:+.2f} std={r.std()*1e4:.1f} AC1={rho1:+.3f} corr(p6,r1)={rho6_1:+.3f} corr(p6,f12)={rho6_12:+.3f} corr(p24,f12)={rho24_12:+.3f}")
    # also check AC of past 12 -> next 12
    # also check price range
    p_lo, p_hi = g["close"].min(), g["close"].max()
    # Check daily L2
    gd = g.groupby("date")["ret"].sum().values
    dl2 = np.corrcoef(gd[:-2], gd[2:])[0, 1]
    dl1 = np.corrcoef(gd[:-1], gd[1:])[0, 1]
    print(f"          price=[{p_lo:.0f},{p_hi:.0f}] daily_AC1={dl1:+.3f} daily_AC2={dl2:+.3f}")

# Check exact price level effect (OU / mean reversion to constant mean?)
print("\n=== 11. PRICE LEVEL & TECHNICAL INDICATORS vs FORWARD RETURN ===")
c = h["close"].values
for name, sig in [
    ("price_level", c),
    ("dist_sma20", c / pd.Series(c).rolling(20).mean().values - 1),
    ("dist_sma60", c / pd.Series(c).rolling(60).mean().values - 1),
    ("dist_sma120", c / pd.Series(c).rolling(120).mean().values - 1),
    ("dist_sma240", c / pd.Series(c).rolling(240).mean().values - 1),
    ("dist_sma600", c / pd.Series(c).rolling(600).mean().values - 1),
    ("ema12-ema26", (pd.Series(c).ewm(span=12,adjust=False).mean() - pd.Series(c).ewm(span=26,adjust=False).mean()).values / c),
    ("ema5-ema20", (pd.Series(c).ewm(span=5,adjust=False).mean() - pd.Series(c).ewm(span=20,adjust=False).mean()).values / c),
    ("ema20-ema60", (pd.Series(c).ewm(span=20,adjust=False).mean() - pd.Series(c).ewm(span=60,adjust=False).mean()).values / c),
    ("rsi14", 0.0),
    ("bb_z20", ((pd.Series(c) - pd.Series(c).rolling(20).mean()) / pd.Series(c).rolling(20).std()).values),
    ("bb_z60", ((pd.Series(c) - pd.Series(c).rolling(60).mean()) / pd.Series(c).rolling(60).std()).values),
]:
    if name == "rsi14":
        delta = np.diff(c, prepend=c[0])
        gain = pd.Series(np.maximum(delta, 0)).ewm(alpha=1/14, adjust=False).mean().values
        loss = pd.Series(np.maximum(-delta, 0)).ewm(alpha=1/14, adjust=False).mean().values
        sig = 100 - 100 / (1 + np.where(loss > 0, gain / np.maximum(loss, 1e-12), 1e9))
    parts = []
    for fh in [1, 3, 6, 12, 24, 48, 120]:
        fwd = pd.Series(c).shift(-fh).values / c - 1
        ok = np.isfinite(sig) & np.isfinite(fwd)
        rho = np.corrcoef(sig[ok], fwd[ok])[0, 1]
        t = rho * np.sqrt(ok.sum())
        parts.append(f"f{fh}:{rho:+.3f}({t:+.1f})")
    print(f"  {name:12s}: " + " ".join(parts))

# Check open-bar overnight behavior: ret[08:00] vs yesterday's close-open and news
print("\n=== 12. INTRADAY CUMULATIVE RETURN & MEAN REVERSION ===")
# Is price drift proportional to yesterday's move? Look at cumulative return from hour 8 to 19
# Check correlation of day t's ret with day t-1's close-to-close in half-year chunks
print("Correlation of hourly ret with avg(prev 1..6 rets) vs avg(prev 13..36 rets) by year:")
p1_6 = pd.Series(rets).rolling(6).mean().shift(1).values
p13_36 = pd.Series(rets).rolling(24).mean().shift(13).values
for yr in sorted(h["year"].unique()):
    if yr == 2020: continue
    m = (h["year"].values == yr) & np.isfinite(p1_6) & np.isfinite(p13_36)
    r1 = np.corrcoef(p1_6[m], rets[m])[0, 1]
    r2 = np.corrcoef(p13_36[m], rets[m])[0, 1]
    print(f"  {yr}: r(p1..6, ret)={r1:+.4f} (t={r1*np.sqrt(m.sum()):+.2f}) | r(p13..36, ret)={r2:+.4f} (t={r2*np.sqrt(m.sum()):+.2f})")

print("\nCheck exact bar-level distribution of ret (check outliers, jumps, rounding, autocorrelation of sign):")
print("  corr(sign(r_{t-1}), sign(r_t)):", np.corrcoef(np.sign(rets[:-1]), np.sign(rets[1:]))[0, 1])
print("  corr(sign(r_{t-2}), sign(r_t)):", np.corrcoef(np.sign(rets[:-2]), np.sign(rets[2:]))[0, 1])
print("  corr(r_{t-1}, sign(r_t)):", np.corrcoef(rets[:-1], np.sign(rets[1:]))[0, 1])
print("  corr(sign(r_{t-1}), r_t):", np.corrcoef(np.sign(rets[:-1]), rets[1:])[0, 1])
# Volatility/ret dependence on |ret_{t-1}|
print("  corr(|r_{t-1}|, r_t):", np.corrcoef(np.abs(rets[:-1]), rets[1:])[0, 1])
print("  corr(r_{t-1}, |r_t|):", np.corrcoef(rets[:-1], np.abs(rets[1:]))[0, 1])
print("  corr(r_{t-1}/std_{t-1}, r_t/std_t):", end=" ")
sd = pd.Series(rets).rolling(24).std().values
ok = np.isfinite(sd[:-1]) & (sd[:-1] > 0) & np.isfinite(sd[1:]) & (sd[1:] > 0)
print(np.corrcoef((rets[:-1]/sd[:-1])[ok], (rets[1:]/sd[1:])[ok])[0, 1])
