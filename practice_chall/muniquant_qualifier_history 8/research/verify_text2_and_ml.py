import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "research"

h = pd.read_csv(BASE / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).sort_values("timestamp").reset_index(drop=True)
n = pd.read_csv(BASE / "news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)

h["ret"] = h["close"] / h["open"] - 1.0
h["hour"] = h["timestamp"].dt.hour
h["date"] = h["timestamp"].dt.date
h["year"] = h["timestamp"].dt.year
h["month"] = h["timestamp"].dt.month
h["dom"] = h["timestamp"].dt.day
h["dow"] = h["timestamp"].dt.dayofweek
h["hy"] = h["year"].astype(str) + np.where(h["month"] <= 6, "H1", "H2")
h["bar_idx"] = np.arange(len(h))

ts_to_idx = dict(zip(h["timestamp"], h["bar_idx"]))
n["t_idx"] = n["tradable_from_bar"].map(ts_to_idx)
n_in = n.dropna(subset=["t_idx"]).copy()
n_in["t_idx"] = n_in["t_idx"].astype(int)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)
n_in["wsgn"] = n_in["sgn"] * n_in["strength"]

N = len(h)
opens = h["open"].values
closes = h["close"].values
rets = h["ret"].values
hours = h["hour"].values
dows_h = h["dow"].values
vols = h["volume_lots"].values
sprs = h["avg_spread_usd"].values

d_idx = np.where(hours == 8)[0]
n_days = len(d_idx)
dates = h.loc[d_idx, "date"].values
dows = pd.to_datetime(dates).dayofweek.values
years = h.loc[d_idx, "year"].values
months = h.loc[d_idx, "month"].values
doms = pd.to_datetime(dates).day.values
hys = h.loc[d_idx, "hy"].values
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)

d_open = opens[d_idx]
d_close = closes[d_idx + 11]
rday = d_close / d_open - 1.0
r19 = closes[d_idx + 11] / opens[d_idx + 11] - 1.0
r18 = closes[d_idx + 10] / opens[d_idx + 10] - 1.0
r17 = closes[d_idx + 9] / opens[d_idx + 9] - 1.0

i_21 = int(np.where(h["year"].values >= 2021)[0][0])
i_25 = int(np.where(h["year"].values >= 2025)[0][0])
i_26 = int(np.where(h["year"].values >= 2026)[0][0])
i_26h1_end = int(np.where(h["hy"].values == "2026H2")[0][0])

# News indicators for 2021-2024 bomb residualization
def get_ind(cat, win, sent):
    sw = n_in[(n_in.category == cat) & (n_in.window == win) & (n_in.sentiment == sent)]
    return (sw.groupby("d").size().reindex(range(n_days), fill_value=0).values >= 1).astype(int)

I_ind = get_ind("INVENTORIES", "pre_open", "negative")
M_ind = get_ind("MACRO", "pre_open", "negative")
P_ind = get_ind("PRODUCTION", "after_close", "positive")

# Residualize rday for 2021-2024 bombs
rday_resid = rday.copy()
m21 = (years >= 2021) & (years <= 2024)
for mask, lbl in [
    (m21 & (dows == 0) & (M_ind == 0), "Mon M=0"),
    (m21 & (dows == 0) & (M_ind == 1), "Mon M=1"),
    (m21 & (dows == 2) & (P_ind == 0), "Wed P=0"),
    (m21 & (dows == 2) & (P_ind == 1), "Wed P=1"),
    (m21 & (dows == 4) & (I_ind == 0), "Fri I=0"),
    (m21 & (dows == 4) & (I_ind == 1), "Fri I=1"),
]:
    rday_resid[mask] = rday[mask] - rday[mask].mean()

def simulate(target_exp: np.ndarray, cost_bps_side: float = 2.5, start_bar: int = 0, end_bar: int | None = None,
             lot_size: int = 25, max_lots: int = 20, capital: float = 1_000_000.0):
    if end_bar is None: end_bar = N
    cash, pos, eq_prev = capital, 0, capital
    hr_rets = np.empty(end_bar - start_bar)
    completed = 0
    bars_held = 0
    fee = cost_bps_side / 10_000.0
    for k, t in enumerate(range(start_bar, end_bar)):
        p_open, p_close = opens[t], closes[t]
        frac = float(np.clip(target_exp[t], -1.0, 1.0))
        if abs(frac) < 1e-12:
            want_pos = 0
        else:
            fill_est = p_open * (1.0 + fee if frac > 0 else 1.0 - fee)
            lots = min(int(np.floor(abs(frac) * eq_prev / (fill_est * lot_size))), max_lots)
            want_pos = lots if frac > 0 else -lots
        delta = want_pos - pos
        if delta != 0:
            fill_p = p_open * (1.0 + fee if delta > 0 else 1.0 - fee)
            cash -= delta * lot_size * fill_p
            if pos != 0 and (want_pos == 0 or (pos > 0) != (want_pos > 0)):
                if bars_held >= 1: completed += 1
                bars_held = 0
            elif pos == 0:
                bars_held = 0
            pos = want_pos
        if pos != 0: bars_held += 1
        eq_now = cash + pos * lot_size * p_close
        hr_rets[k] = eq_now / eq_prev - 1.0
        eq_prev = eq_now
    if pos != 0:
        fill_p = closes[end_bar - 1] * (1.0 - fee if pos > 0 else 1.0 + fee)
        cash += pos * lot_size * fill_p
        if bars_held >= 1: completed += 1
        eq_prev_last = eq_prev / (1.0 + hr_rets[-1])
        hr_rets[-1] = cash / eq_prev_last - 1.0
        eq_final = cash
    else:
        eq_final = eq_prev
    sd = np.std(hr_rets, ddof=1)
    sr = float(np.mean(hr_rets) / sd * np.sqrt(2040)) if sd > 0 else 0.0
    return {"sr": sr, "ret_pct": (eq_final / capital - 1.0) * 100.0, "trades": completed, "hr": hr_rets}

def fast_sr(pos_arr, r_arr, cost_bps_side=2.5, bars_per_session=2040):
    turn = np.abs(np.diff(np.r_[0.0, pos_arr]))
    net = pos_arr * r_arr - turn * (cost_bps_side / 10_000.0)
    sd = np.std(net, ddof=1)
    return float(np.mean(net) / sd * np.sqrt(bars_per_session)) if sd > 0 else 0.0

def fast_gross_sr(pos_arr, r_arr, bars_per_session=2040):
    g = pos_arr * r_arr
    sd = np.std(g, ddof=1)
    return float(np.mean(g) / sd * np.sqrt(bars_per_session)) if sd > 0 else 0.0

print("=================================================================")
print("1. HOURLY SMA CROSSOVERS: Inv SMA(20/60), SMA(12/26), PLATEAU GRID")
print("=================================================================")
close_s = pd.Series(closes)
smas = {w: close_s.rolling(w).mean().values for w in [3, 5, 8, 10, 12, 16, 20, 24, 26, 30, 36, 40, 48, 60, 72, 96, 120]}

def make_sma_pos(f, s, invert=False):
    diff = smas[f] - smas[s]
    sig = np.sign(diff)
    if invert: sig = -sig
    sig = np.nan_to_num(sig, 0.0)
    # Strictly causal: signal observed at close of bar t -> held during bar t+1 (open t+1 == close t)
    pos = np.r_[0.0, sig[:-1]]
    return pos

# Print specific named candidates using exact server-rules simulator
named_sma = [
    ("Inv SMA(20/60)", 20, 60, True),
    ("SMA(12/26) trend", 12, 26, False),
    ("SMA(5/20) trend", 5, 20, False),
    ("Inv SMA(16/48)", 16, 48, True),
    ("Inv SMA(24/60)", 24, 60, True),
    ("Inv SMA(20/72)", 20, 72, True),
    ("Inv SMA(30/72)", 30, 72, True),
    ("SMA(10/24) trend", 10, 24, False),
    ("SMA(12/24) trend", 12, 24, False),
    ("SMA(12/30) trend", 12, 30, False),
    ("SMA(10/30) trend", 10, 30, False),
    ("SMA(8/20) trend", 8, 20, False),
]
for lbl, f, s, inv in named_sma:
    p = make_sma_pos(f, s, inv)
    r21 = simulate(p, 2.5, i_21, i_25)
    r25_only = simulate(p, 2.5, i_25, i_26)
    r26_only = simulate(p, 2.5, i_26, N)
    r26h1 = simulate(p, 2.5, i_26, i_26h1_end)
    r26h2 = simulate(p, 2.5, i_26h1_end, N)
    r25 = simulate(p, 2.5, i_25, N)
    rall = simulate(p, 2.5, i_21, N)
    r25_c2 = simulate(p, 5.0, i_25, N)
    # Gross SR
    g21 = fast_gross_sr(p[i_21:i_25], rets[i_21:i_25])
    g25 = fast_gross_sr(p[i_25:i_26], rets[i_25:i_26])
    g26 = fast_gross_sr(p[i_26:], rets[i_26:])
    print(f"  {lbl:17s} | gross 21-24:{g21:+5.2f} 25:{g25:+5.2f} 26:{g26:+5.2f} | "
          f"NET 21-24:{r21['sr']:+5.2f}({r21['trades']:3d}t) 25:{r25_only['sr']:+5.2f}({r25_only['trades']:3d}t) "
          f"26:{r26_only['sr']:+5.2f}({r26_only['trades']:3d}t) [26H1:{r26h1['sr']:+5.2f} 26H2:{r26h2['sr']:+5.2f}] | "
          f"25-26:{r25['sr']:+5.2f}(2x:{r25_c2['sr']:+5.2f}) ALL:{rall['sr']:+5.2f}")

# Check EMA(12/26), EMA(20/60), MACD(12,26,9)
print("\n  EMA & MACD comparison:")
for nm, sig in [
    ("EMA(12/26) trend", np.sign(close_s.ewm(span=12, adjust=False).mean() - close_s.ewm(span=26, adjust=False).mean()).values),
    ("Inv EMA(20/60)", -np.sign(close_s.ewm(span=20, adjust=False).mean() - close_s.ewm(span=60, adjust=False).mean()).values),
    ("MACD(12,26,9)", np.sign((close_s.ewm(span=12, adjust=False).mean() - close_s.ewm(span=26, adjust=False).mean()) -
                              (close_s.ewm(span=12, adjust=False).mean() - close_s.ewm(span=26, adjust=False).mean()).ewm(span=9, adjust=False).mean()).values),
]:
    p = np.r_[0.0, np.nan_to_num(np.array(sig[:-1], dtype=float, copy=True), nan=0.0)]
    r21 = simulate(p, 2.5, i_21, i_25)
    r25o = simulate(p, 2.5, i_25, i_26)
    r26o = simulate(p, 2.5, i_26, N)
    r25 = simulate(p, 2.5, i_25, N)
    print(f"    {nm:17s} | 21-24:{r21['sr']:+5.2f}({r21['trades']}t) 25:{r25o['sr']:+5.2f}({r25o['trades']}t) 26:{r26o['sr']:+5.2f}({r26o['trades']}t) 25-26:{r25['sr']:+5.2f}")

# Full (fast, slow) grid for Trend (positive = trend, negative = inv trend)
fasts = [3, 5, 8, 10, 12, 16, 20, 24, 30, 36]
slows = [12, 16, 20, 24, 26, 30, 40, 48, 60, 72, 96, 120]
mat_21 = np.full((len(fasts), len(slows)), np.nan)
mat_25 = np.full((len(fasts), len(slows)), np.nan)
mat_26 = np.full((len(fasts), len(slows)), np.nan)
mat_2526 = np.full((len(fasts), len(slows)), np.nan)
mat_inv_all = np.full((len(fasts), len(slows)), np.nan)
mat_g25 = np.full((len(fasts), len(slows)), np.nan)
mat_g26 = np.full((len(fasts), len(slows)), np.nan)

for fi, f in enumerate(fasts):
    for si, s in enumerate(slows):
        if f >= s: continue
        p = make_sma_pos(f, s, False)
        # Note: for trend gross SR is sign; flip sign for net inv
        mat_g25[fi, si] = fast_gross_sr(p[i_25:i_26], rets[i_25:i_26])
        mat_g26[fi, si] = fast_gross_sr(p[i_26:], rets[i_26:])
        mat_21[fi, si] = fast_sr(p[i_21:i_25], rets[i_21:i_25], 2.5)
        mat_25[fi, si] = fast_sr(p[i_25:i_26], rets[i_25:i_26], 2.5)
        mat_26[fi, si] = fast_sr(p[i_26:], rets[i_26:], 2.5)
        mat_2526[fi, si] = fast_sr(p[i_25:], rets[i_25:], 2.5)
        pi = -p
        mat_inv_all[fi, si] = fast_sr(pi[i_21:], rets[i_21:], 2.5)

print("\n  Trend GROSS SR 2025 (pos=trend works, neg=Inv works):")
hdr = "  f\\s  " + " ".join(f"{s:6d}" for s in slows)
print(hdr)
for fi, f in enumerate(fasts):
    print(f"  {f:3d}  " + " ".join(f"{mat_g25[fi,si]:+6.2f}" if not np.isnan(mat_g25[fi,si]) else "     ." for si in range(len(slows))))

print("\n  Trend GROSS SR 2026 (pos=trend works, neg=Inv works):")
print(hdr)
for fi, f in enumerate(fasts):
    print(f"  {f:3d}  " + " ".join(f"{mat_g26[fi,si]:+6.2f}" if not np.isnan(mat_g26[fi,si]) else "     ." for si in range(len(slows))))

# Check exact linear return-lag weights of Inv SMA(20/60) and SMA(12/26) & half-year SR!
print("\n  Half-year NET SR of Inv SMA(20/60) and SMA(12/26) and Inv SMA(20/60)+SMA(12/26):")
p_inv2060 = make_sma_pos(20, 60, True)
p_tr1226 = make_sma_pos(12, 26, False)
hy_list = sorted(set(h.loc[h["year"] >= 2021, "hy"]))
for lbl, p in [("Inv SMA(20/60)", p_inv2060), ("SMA(12/26)", p_tr1226)]:
    vals = []
    for hy in hy_list:
        m = (h["hy"] == hy).values
        vals.append(f"{hy[2:]}:{fast_sr(p[m], rets[m], 2.5):+.2f}")
    pos_cnt = sum(fast_sr(p[(h['hy']==hy).values], rets[(h['hy']==hy).values], 2.5) > 0 for hy in hy_list)
    print(f"    {lbl:15s} ({pos_cnt}/12 >0): " + " ".join(vals))

# Correlation of Inv SMA(20/60), SMA(12/26) with daily signals (d2, SMA60_day, FRI)
p_d2 = np.zeros(N)
p_sma60d = np.zeros(N)
ma60d = pd.Series(d_open).rolling(60, min_periods=30).mean().values
for d in range(2, n_days):
    bi = d_idx[d]
    p_d2[bi:bi+12] = -np.sign(rday[d-2])
    if d >= 60:
        p_sma60d[bi:bi+12] = np.clip(-(d_open[d] - ma60d[d-1]) / (0.08 * ma60d[d-1]), -1.0, 1.0)
print("\n  Exposure & PnL correlations (2025-2026 hourly):")
names_c = ["Inv20/60", "Tr12/26", "D2_bin", "SMA60d"]
arrs_c = [p_inv2060[i_25:], p_tr1226[i_25:], p_d2[i_25:], p_sma60d[i_25:]]
pnl_c = [a * rets[i_25:] for a in arrs_c]
print("  Exp corr:", np.round(np.corrcoef(arrs_c), 2).tolist())
print("  PnL corr:", np.round(np.corrcoef(pnl_c), 2).tolist())

# Hourly ACF 1..72 in 2025 vs 2026 vs 2021-24
def acf_arr(x, max_lag=72):
    x = x - x.mean()
    d = np.dot(x, x)
    return np.array([np.dot(x[:-k], x[k:]) / d for k in range(1, max_lag + 1)])

acf25 = acf_arr(rets[i_25:i_26], 72)
acf26 = acf_arr(rets[i_26:], 72)
acf21 = acf_arr(rets[i_21:i_25], 72)
print(f"\n  Hourly ACF 1..72 top |r| in 2025 (SE={1/np.sqrt(i_26-i_25):.4f}) & 2026 (SE={1/np.sqrt(N-i_26):.4f}):")
for k in range(72):
    if abs(acf25[k]) > 0.038 or abs(acf26[k]) > 0.038 or (acf25[k]*acf26[k] > 0 and abs(acf25[k]) > 0.025 and abs(acf26[k]) > 0.025):
        print(f"    lag {k+1:2d}: 21-24={acf21[k]:+.4f}  2025={acf25[k]:+.4f}  2026={acf26[k]:+.4f}  25-26={(acf25[k]+acf26[k])/2:+.4f}")

# Check Inv SMA(20/60) & SMA(12/26) against 500-sim RW Monte Carlo (shuffle hourly returns)
print("\n  Permutation / Shuffle MC (500 sims on 2025-2026 hourly rets):")
rng = np.random.default_rng(42)
r2526 = rets[i_25:]
mc_i2060, mc_t1226 = [], []
real_i2060_g = fast_gross_sr(p_inv2060[i_25:], r2526)
real_t1226_g = fast_gross_sr(p_tr1226[i_25:], r2526)
for _ in range(500):
    sr = rng.permutation(r2526)
    sc = np.r_[2000.0, 2000.0 * np.cumprod(1.0 + sr)]
    ss = pd.Series(sc[:-1])
    s12, s26 = ss.rolling(12).mean().values, ss.rolling(26).mean().values
    s20, s60 = ss.rolling(20).mean().values, ss.rolling(60).mean().values
    pt = np.r_[0.0, np.nan_to_num(np.sign(s12 - s26)[:-1], 0.0)]
    pi = np.r_[0.0, np.nan_to_num(-np.sign(s20 - s60)[:-1], 0.0)]
    mc_t1226.append(fast_gross_sr(pt, sr))
    mc_i2060.append(fast_gross_sr(pi, sr))
mc_t1226 = np.array(mc_t1226); mc_i2060 = np.array(mc_i2060)
print(f"    Inv SMA(20/60) 25-26 gross SR={real_i2060_g:+.2f} vs MC mean={mc_i2060.mean():+.2f}, p95={np.percentile(mc_i2060,95):+.2f}, p={(mc_i2060>=real_i2060_g).mean():.4f}")
print(f"    SMA(12/26)     25-26 gross SR={real_t1226_g:+.2f} vs MC mean={mc_t1226.mean():+.2f}, p95={np.percentile(mc_t1226,95):+.2f}, p={(mc_t1226>=real_t1226_g).mean():.4f}")

# Check ALL-6yr MC (and 2021-24 residualized? Keep simple: check 25-26 grid max!)
print(f"  25-26 grid summary ({np.sum(~np.isnan(mat_25))} pairs):")
print(f"    Trend net>0 in BOTH 25&26: {int(np.nansum((mat_25>0)&(mat_26>0)))} pairs (max min(25,26)={np.nanmax(np.fmin(mat_25,mat_26)):+.2f})")
print(f"    Inv net>0 in BOTH 25&26:   {int(np.nansum((mat_25<0)&(mat_26<0)))} pairs")
inv_g25 = -mat_g25; inv_g26 = -mat_g26
print(f"    Inv GROSS>0 in BOTH 25&26: {int(np.nansum((inv_g25>0)&(inv_g26>0)))}/{int(np.sum(~np.isnan(mat_25)))} pairs")
print(f"    Trd GROSS>0 in BOTH 25&26: {int(np.nansum((mat_g25>0)&(mat_g26>0)))}/{int(np.sum(~np.isnan(mat_25)))} pairs")

print("\n=================================================================")
print("2. TUE -> THU DAILY LAG-2 REVERSAL CHECK")
print("=================================================================")
wd_names = ["Mon", "Tue", "Wed", "Thu", "Fri"]
r_d2_raw = np.r_[np.nan, np.nan, rday[:-2]]
r_d2_res = np.r_[np.nan, np.nan, rday_resid[:-2]]
m_all = years >= 2021
m_2526 = years >= 2025
m_25 = years == 2025
m_26 = years == 2026

dow_corrs_21, dow_corrs_25 = [], []
for dw in range(5):
    def ct(mask, x, y):
        v = mask & np.isfinite(x) & np.isfinite(y)
        r, p = stats.pearsonr(x[v], y[v])
        t = r * np.sqrt((v.sum()-2)/(1-r*r+1e-12))
        return r, t, v.sum()
    r21, t21, n21 = ct(m21 & (dows==dw), r_d2_res, rday_resid)
    r21_raw, t21_raw, _ = ct(m21 & (dows==dw), r_d2_raw, rday)
    r25, t25, n25 = ct(m_2526 & (dows==dw), r_d2_raw, rday)
    r25o, _, _ = ct(m_25 & (dows==dw), r_d2_raw, rday)
    r26o, _, _ = ct(m_26 & (dows==dw), r_d2_raw, rday)
    rall, tall, nall = ct(m_all & (dows==dw), r_d2_raw, rday)
    rall_r, tall_r, _ = ct(m_all & (dows==dw), r_d2_res, rday_resid)
    dow_corrs_21.append(r21); dow_corrs_25.append(r25)
    print(f"  {wd_names[(dw-2)%5]}->{wd_names[dw]}: 21-24_raw={r21_raw:+.3f}({t21_raw:+.2f}) res={r21:+.3f}({t21:+.2f}) | "
          f"25={r25o:+.3f} 26={r26o:+.3f} 25-26={r25:+.3f}({t25:+.2f}) | ALL_raw={rall:+.3f}({tall:+.2f}) ALL_res={rall_r:+.3f}({tall_r:+.2f})")

# Statistical test: is Thu (dow==3) significantly more negative than other days?
def diff_r_test(mask_a, mask_b, x, y):
    va = mask_a & np.isfinite(x) & np.isfinite(y)
    vb = mask_b & np.isfinite(x) & np.isfinite(y)
    ra = np.corrcoef(x[va], y[va])[0, 1]
    rb = np.corrcoef(x[vb], y[vb])[0, 1]
    z = (np.arctanh(ra) - np.arctanh(rb)) / np.sqrt(1/(va.sum()-3) + 1/(vb.sum()-3))
    p = 2 * stats.norm.sf(abs(z))
    return ra, rb, z, p

ra, rb, z, p = diff_r_test(m_all & (dows==3), m_all & (dows!=3), r_d2_res, rday_resid)
print(f"  Fisher z (Thu vs non-Thu, ALL resid): r_Thu={ra:+.3f} vs r_other={rb:+.3f}, z={z:+.2f}, p={p:.4f}")
ra2, rb2, z2, p2 = diff_r_test(m_2526 & (dows==3), m_2526 & (dows!=3), r_d2_raw, rday)
print(f"  Fisher z (Thu vs non-Thu, 25-26 raw): r_Thu={ra2:+.3f} vs r_other={rb2:+.3f}, z={z2:+.2f}, p={p2:.4f}")
ra3, rb3, z3, p3 = diff_r_test(m21 & (dows==3), m21 & (dows!=3), r_d2_res, rday_resid)
print(f"  Fisher z (Thu vs non-Thu, 21-24 res): r_Thu={ra3:+.3f} vs r_other={rb3:+.3f}, z={z3:+.2f}, p={p3:.4f}")

# Check ALL binary d2 returns by weekday (bps/day!)
print("  Binary sign(-r_d2) * rday mean bps (21-24 res / 25-26 / ALL res):")
for dw in range(5):
    v21 = m21 & (dows==dw) & np.isfinite(r_d2_res)
    v25 = m_2526 & (dows==dw) & np.isfinite(r_d2_raw)
    va = m_all & (dows==dw) & np.isfinite(r_d2_res)
    g21 = (-np.sign(r_d2_res[v21]) * rday_resid[v21]).mean() * 1e4
    g25 = (-np.sign(r_d2_raw[v25]) * rday[v25]).mean() * 1e4
    ga = (-np.sign(r_d2_res[va]) * rday_resid[va]).mean() * 1e4
    print(f"    {wd_names[dw]}: 21-24_res={g21:+5.1f}bp  25-26={g25:+5.1f}bp  ALL_res={ga:+5.1f}bp")

# Check 25-cell (src_dow -> dst_dow) max |r| for lag 1..2 in 25-26 & ALL resid
print("  Full 5x5 lag-2 (same week? d-2 -> d already checked above, check cross lag 1,3,4,5):")
for lag in [1, 2, 3, 4, 5]:
    rl = np.r_[[np.nan]*lag, rday[:-lag]]
    rlr = np.r_[[np.nan]*lag, rday_resid[:-lag]]
    hits = []
    for dw in range(5):
        v = m_all & (dows==dw) & np.isfinite(rlr)
        r = np.corrcoef(rlr[v], rday_resid[v])[0, 1]
        t = r * np.sqrt((v.sum()-2)/(1-r*r))
        v25 = m_2526 & (dows==dw) & np.isfinite(rl)
        r25 = np.corrcoef(rl[v25], rday[v25])[0, 1]
        if abs(t) > 2.5:
            hits.append(f"{wd_names[(dw-lag)%5]}->{wd_names[dw]}:ALLr={r:+.3f}(t={t:+.2f}),25-26={r25:+.3f}")
    print(f"    lag={lag}: " + (" | ".join(hits) if hits else "none |t|>2.5"))

print("\n=================================================================")
print("3. TIGHT-SPREAD (sp_rel < 0.75) LAG-1 MOMENTUM & NEWS CONFOUND")
print("=================================================================")
# Causal expanding hour-of-day mean spread (and full-sample check)
hr_mean_sp = h.groupby("hour")["avg_spread_usd"].transform("mean").values
sp_rel_full = sprs / hr_mean_sp
sp_rel_causal = np.full(N, np.nan)
for hr in range(8, 20):
    idx = np.where(hours == hr)[0]
    exp_m = pd.Series(sprs[idx]).expanding(min_periods=20).mean().shift(1).values
    sp_rel_causal[idx] = sprs[idx] / exp_m

# has_news indicator per bar
bar_nc = n_in.groupby("t_idx").size().reindex(range(N), fill_value=0).values
has_news = (bar_nc > 0).astype(int)
next_ret = np.r_[rets[1:], np.nan]

print("  Check news -> volume & spread within-hour (2021-24 vs 2025-26):")
for lbl, m in [("2021-24", (h["year"]>=2021)&(h["year"]<=2024)), ("2025-26", h["year"]>=2025)]:
    m = m.values & (hours >= 9) & (hours <= 18) # hrs 9..18 have intraday news
    dfm = h.loc[m].copy()
    dfm["hn"] = has_news[m]
    v_corr = dfm.groupby("hour").apply(lambda g: g["volume_lots"].corr(g["hn"])).mean()
    s_corr = dfm.groupby("hour").apply(lambda g: g["avg_spread_usd"].corr(g["hn"])).mean()
    v_ratio = dfm[dfm.hn==1]["volume_lots"].mean() / dfm[dfm.hn==0]["volume_lots"].mean() - 1
    s_diff = dfm[dfm.hn==1]["avg_spread_usd"].mean() - dfm[dfm.hn==0]["avg_spread_usd"].mean()
    print(f"    {lbl} (hrs 09..18): mean_within_hr r(vol,news)={v_corr:+.3f} ({v_ratio*100:+.1f}%), r(spr,news)={s_corr:+.3f} (${s_diff:+.2f})")

print("\n  sp_rel_causal < 0.75 vs has_news overlap & lag-1 momentum:")
for cond_lbl, cond in [
    ("ALL bars", np.ones(N, bool)),
    ("sp_rel<0.75 (causal)", sp_rel_causal < 0.75),
    ("sp_rel<0.75 & news=0", (sp_rel_causal < 0.75) & (has_news == 0)),
    ("sp_rel<0.75 & news=1", (sp_rel_causal < 0.75) & (has_news == 1)),
    ("sp_rel 0.75-1.0 & n=0", (sp_rel_causal >= 0.75) & (sp_rel_causal < 1.0) & (has_news == 0)),
    ("sp_rel>=1.0 & news=0", (sp_rel_causal >= 1.0) & (has_news == 0)),
    ("sp_rel>=1.0 & news=1", (sp_rel_causal >= 1.0) & (has_news == 1)),
    ("has_news==0 (all)", has_news == 0),
    ("has_news==1 (all)", has_news == 1),
    ("sp_rel<0.75 (full)", sp_rel_full < 0.75),
    ("sp_rel<0.75 & hr!=19", (sp_rel_causal < 0.75) & (hours != 19)),
    ("sp_rel<0.75 & hr==19", (sp_rel_causal < 0.75) & (hours == 19)),
    ("sp_rel<0.75 & hr!=19 & n=0", (sp_rel_causal < 0.75) & (hours != 19) & (has_news == 0)),
]:
    out = []
    for era, em in [("21-24", (h["year"]>=2021)&(h["year"]<=2024)), ("25", h["year"]==2025), ("26", h["year"]==2026), ("25-26", h["year"]>=2025)]:
        v = em.values & cond & np.isfinite(next_ret)
        if v.sum() < 20:
            out.append(f"{era}:n={v.sum()}")
            continue
        r = np.corrcoef(rets[v], next_ret[v])[0, 1]
        t = r * np.sqrt((v.sum()-2)/(1-r*r))
        g_bp = (np.sign(rets[v]) * next_ret[v]).mean() * 1e4
        out.append(f"{era}:r={r:+.3f}(t={t:+.2f},{g_bp:+.1f}bp,n={v.sum()})")
    print(f"    {cond_lbl:26s} | " + " | ".join(out))

# Check move-size filter on sp_rel<0.75 lag-1 (net of 5 bps RT!)
print("\n  sp_rel_causal < 0.75 & |r[t]| >= thr (net of 5 bps RT, excl hour 19? tested both):")
for excl19 in [False, True]:
    print(f"   [excl_hr19={excl19}]:")
    for thr in [0, 0.002, 0.003, 0.004, 0.005, 0.007, 0.009]:
        line = []
        for era, em in [("21-24", (h["year"]>=2021)&(h["year"]<=2024)), ("25-26", h["year"]>=2025), ("ALL", h["year"]>=2021)]:
            v = em.values & (sp_rel_causal < 0.75) & (np.abs(rets) >= thr) & np.isfinite(next_ret)
            if excl19: v = v & (hours != 19)
            if v.sum() < 15:
                line.append(f"{era}:n={v.sum()}"); continue
            g = (np.sign(rets[v]) * next_ret[v]) * 1e4
            net = g - 5.0
            t = net.mean() / (net.std(ddof=1) + 1e-9) * np.sqrt(len(net))
            line.append(f"{era}:g={g.mean():+.1f} net={net.mean():+.1f}(t={t:+.2f},n={v.sum()})")
        print(f"    thr={thr*1e4:3.0f}bp: " + " | ".join(line))

# Check sp_rel deciles/quintiles on 2025-26 lag-1
print("\n  sp_rel_causal quintiles lag-1 corr (excluding hour 19 & 08?):")
q_edges = [0, 0.65, 0.75, 0.85, 1.0, 1.2, 5.0]
sp_q_21, sp_q_25, sp_q_lbls = [], [], []
for a, b in zip(q_edges[:-1], q_edges[1:]):
    lbl = f"{a:.2f}-{b:.2f}"
    sp_q_lbls.append(lbl)
    v21 = (h["year"].values>=2021)&(h["year"].values<=2024)&(sp_rel_causal>=a)&(sp_rel_causal<b)&np.isfinite(next_ret)
    v25 = (h["year"].values>=2025)&(sp_rel_causal>=a)&(sp_rel_causal<b)&np.isfinite(next_ret)
    r21 = np.corrcoef(rets[v21], next_ret[v21])[0, 1]
    r25 = np.corrcoef(rets[v25], next_ret[v25])[0, 1]
    sp_q_21.append(r21); sp_q_25.append(r25)
    print(f"    [{lbl}]: 21-24={r21:+.3f}(n={v21.sum():4d})  25-26={r25:+.3f}(n={v25.sum():4d})  news%={100*has_news[v25].mean():4.1f}%")

# Also check if sp_rel_causal < 0.75 lags onto next bar inside exact hour (controlling for hour)
# Note: does `sp_rel_causal < 0.75` also have higher volume_lots (negative corr)?
v_m = np.isfinite(sp_rel_causal)
print(f"  corr(sp_rel_causal, volume_lots)={np.corrcoef(sp_rel_causal[v_m], vols[v_m])[0,1]:+.3f}, corr(sp_rel_causal, has_news)={np.corrcoef(sp_rel_causal[v_m], has_news[v_m])[0,1]:+.3f}")

print("\n=================================================================")
print("4. RE-VERIFY FRI ENE_pre_s vs ENE_pre_p/n & TEXT-2 REJECTIONS")
print("=================================================================")
ene_pre = n_in[(n_in.category == "ENERGY_COSTS") & (n_in.window == "pre_open")]
ene_pre_s = ene_pre.groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).values
ene_pre_p = ene_pre[ene_pre.sentiment == "positive"].groupby("d").size().reindex(range(n_days), fill_value=0).values
ene_pre_n = ene_pre[ene_pre.sentiment == "negative"].groupby("d").size().reindex(range(n_days), fill_value=0).values

for nm, feat in [("FRI ENE_pre_s (pos-neg)", ene_pre_s), ("FRI ENE_pre_p (pos only)", ene_pre_p), ("FRI ENE_pre_n (neg only)", ene_pre_n)]:
    res = []
    for lbl, m in [
        ("21-24_raw", m21 & (dows==4)),
        ("21-24_res", m21 & (dows==4)),
        ("21-24_I=1", m21 & (dows==4) & (I_ind==1)),
        ("21-24_I=0", m21 & (dows==4) & (I_ind==0)),
        ("25-26", m_2526 & (dows==4)),
        ("ALL_res", m_all & (dows==4)),
    ]:
        y = rday if lbl in ("21-24_raw", "21-24_I=1", "21-24_I=0", "25-26") else rday_resid
        r, p = stats.pearsonr(feat[m], y[m])
        t = r * np.sqrt((m.sum()-2)/(1-r*r))
        res.append(f"{lbl}:{r:+.3f}(t={t:+.2f})")
    print(f"  {nm:26s} | " + " ".join(res))

# Check Tue 08:00 dip, PHYSICAL_DEMAND overnight > +0.5, dom=20/25
r08 = closes[d_idx] / opens[d_idx] - 1.0
print(f"\n  Tue 08:00 dip: 21-24={r08[m21&(dows==1)].mean()*1e4:+.1f}bp (t={stats.ttest_1samp(r08[m21&(dows==1)],0).statistic:+.2f}), "
      f"25-26={r08[m_2526&(dows==1)].mean()*1e4:+.1f}bp (t={stats.ttest_1samp(r08[m_2526&(dows==1)],0).statistic:+.2f})")
pd_ov = n_in[(n_in.category == "PHYSICAL_DEMAND") & (n_in.window.isin(["after_close", "pre_open"]))]
pd_ws = pd_ov.groupby("d")["wsgn"].sum().reindex(range(n_days), fill_value=0).values
for lbl, m in [("21-24_res", m21), ("25", m_25), ("26", m_26), ("ALL_res", m_all)]:
    mm = m & (pd_ws > 0.5)
    y = rday_resid if "res" in lbl else rday
    print(f"  PHYS_DEM ov net_str>0.5 {lbl:9s}: n={mm.sum():2d}, mean={y[mm].mean()*1e4:+.1f}bp, t={stats.ttest_1samp(y[mm],0).statistic:+.2f}")
for dm in [20, 25]:
    print(f"  dom={dm}: 21-24_res={rday_resid[m21&(doms==dm)].mean()*1e4:+.1f}bp, 25-26={rday[m_2526&(doms==dm)].mean()*1e4:+.1f}bp")

print("\n=================================================================")
print("5. BIDIRECTIONAL WALK-FORWARD ML NONLINEAR SCAN (70+ FEATURES)")
print("=================================================================")
# --- A) HOURLY FEATURE MATRIX ---
f_h = pd.DataFrame(index=h.index)
for k in [1, 2, 3, 4, 5, 6, 8, 12, 18, 24, 36, 48, 72]:
    f_h[f"ret_lag{k}"] = h["ret"].shift(k-1)  # at end of bar t, ret[t] is known
for w in [6, 12, 24, 48, 72, 120]:
    f_h[f"rmean_{w}"] = h["ret"].rolling(w).mean()
    f_h[f"rstd_{w}"] = h["ret"].rolling(w).std()
    f_h[f"p_ma_{w}"] = close_s / close_s.rolling(w).mean() - 1.0
f_h["sma_12_26"] = (smas[12] - smas[26]) / closes
f_h["sma_20_60"] = (smas[20] - smas[60]) / closes
f_h["sma_5_20"] = (smas[5] - smas[20]) / closes
delta_c = close_s.diff()
for w in [6, 14]:
    up = delta_c.clip(lower=0).rolling(w).mean()
    dn = (-delta_c.clip(upper=0)).rolling(w).mean()
    f_h[f"rsi_{w}"] = 100 - 100 / (1 + up / (dn + 1e-9))
f_h["bb_z20"] = (close_s - close_s.rolling(20).mean()) / (close_s.rolling(20).std() + 1e-9)
f_h["rng"] = (h["high"] - h["low"]) / h["open"]
f_h["clv"] = (h["close"] - h["low"]) / (h["high"] - h["low"] + 1e-9) - 0.5
f_h["sp_rel"] = sp_rel_causal
hr_mean_vol = pd.Series(np.nan, index=h.index)
for hr in range(8, 20):
    idx = np.where(hours == hr)[0]
    exp_v = pd.Series(vols[idx]).expanding(min_periods=20).mean().shift(1).values
    hr_mean_vol.iloc[idx] = vols[idx] / exp_v
f_h["vol_rel"] = hr_mean_vol.values
f_h["has_news"] = has_news
f_h["news_cnt"] = bar_nc
f_h["hour"] = hours
f_h["dow"] = dows_h
f_h["dom"] = h["dom"].values
# News features for current bar (tradable at bar t) and cumulative day
bar_sgn_by_cat = n_in.pivot_table(index="t_idx", columns="category", values="wsgn", aggfunc="sum", fill_value=0.0).reindex(range(N), fill_value=0.0)
for c in bar_sgn_by_cat.columns:
    f_h[f"nbar_{c[:4]}"] = bar_sgn_by_cat[c].values
    f_h[f"nbar_{c[:4]}_r6"] = bar_sgn_by_cat[c].rolling(6).sum().values
# Daily-level causal context known at bar t
bar_day_idx = np.array([idx_to_day[i] for i in range(N)])
ma60d_shift = np.r_[np.nan, ma60d[:-1]]
d_dev60 = (d_open - ma60d_shift) / ma60d_shift
f_h["d_rd1"] = np.r_[np.nan, rday[:-1]][bar_day_idx]
f_h["d_rd2"] = np.r_[np.nan, np.nan, rday[:-2]][bar_day_idx]
f_h["d_dev60"] = d_dev60[bar_day_idx]
f_h["fri_ene"] = ((dows == 4) * ene_pre_s)[bar_day_idx]
f_h["sp_x_ret"] = f_h["sp_rel"] * f_h["ret_lag1"]
f_h["hn_x_ret"] = f_h["has_news"] * f_h["ret_lag1"]

print(f"  Hourly feature count: {f_h.shape[1]}")
# Targets: next 1h (t+1), next 6h, next 12h (all starting strictly at t+1 open == t close)
y1h = close_s.shift(-1) / close_s - 1.0
y6h = close_s.shift(-6) / close_s - 1.0
y12h = close_s.shift(-12) / close_s - 1.0

splits_h = [
    ("2025->2026", (h["year"]==2025).values, (h["year"]==2026).values),
    ("2026->2025", (h["year"]==2026).values, (h["year"]==2025).values),
    ("21-24->25-26", ((h["year"]>=2021)&(h["year"]<=2024)).values, (h["year"]>=2025).values),
]

for tgt_nm, y_s, step_eval in [("fut1h", y1h, 1), ("fut6h", y6h, 6), ("fut12h", y12h, 12)]:
    print(f"\n  [HOURLY {tgt_nm} (non-overlapping step={step_eval})]")
    yv = y_s.values
    for sp_nm, tr_m, te_m in splits_h:
        valid = f_h.notna().all(axis=1).values & np.isfinite(yv)
        tr = tr_m & valid
        te = te_m & valid
        X_tr, y_tr = f_h.loc[tr].values, yv[tr]
        X_te, y_te = f_h.loc[te].values, yv[te]
        # Evaluate non-overlapping subset on test
        idx_te_sub = np.arange(0, len(y_te), step_eval)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr); X_te_s = sc.transform(X_te)
        rg = Ridge(alpha=5000.0).fit(X_tr_s, y_tr)
        pr_rg = rg.predict(X_te_s)[idx_te_sub]
        r_rg = np.corrcoef(pr_rg, y_te[idx_te_sub])[0, 1]
        g_rg = (np.sign(pr_rg) * y_te[idx_te_sub]).mean() * 1e4
        gb = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=150,
                                           min_samples_leaf=80, l2_regularization=20.0, random_state=42)
        gb.fit(X_tr, y_tr)
        pr_gb = gb.predict(X_te)[idx_te_sub]
        r_gb = np.corrcoef(pr_gb, y_te[idx_te_sub])[0, 1]
        g_gb = (np.sign(pr_gb) * y_te[idx_te_sub]).mean() * 1e4
        # Top Ridge coefs
        top_i = np.argsort(-np.abs(rg.coef_))[:4]
        top_str = ", ".join(f"{f_h.columns[j]}:{rg.coef_[j]*1e4:+.2f}" for j in top_i)
        print(f"    {sp_nm:12s} | Ridge r={r_rg:+.3f} (gross {g_rg:+.1f}bp) | HGB r={r_gb:+.3f} (gross {g_gb:+.1f}bp) | top=[{top_str}]")

# --- B) DAILY FEATURE MATRIX ---
cats = sorted(n_in["category"].unique())
wins = ["after_close", "pre_open"]
f_d = pd.DataFrame(index=range(n_days))
for c in cats:
    for w in wins:
        sw = n_in[(n_in.category == c) & (n_in.window == w)]
        f_d[f"{c[:4]}_{w[:3]}_cnt"] = sw.groupby("d").size().reindex(range(n_days), fill_value=0).values
        f_d[f"{c[:4]}_{w[:3]}_s"] = sw.groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).values
        f_d[f"{c[:4]}_{w[:3]}_ws"] = sw.groupby("d")["wsgn"].sum().reindex(range(n_days), fill_value=0).values
    # Zero indicator for big4
    if c in ("INVENTORIES", "MACRO", "PRODUCTION", "ENERGY_COSTS"):
        for w in wins:
            sw = n_in[(n_in.category == c) & (n_in.window == w)]
            f_d[f"{c[:4]}_{w[:3]}_p0"] = (sw[sw.sentiment=="positive"].groupby("d").size().reindex(range(n_days), fill_value=0).values == 0).astype(float)
            f_d[f"{c[:4]}_{w[:3]}_n0"] = (sw[sw.sentiment=="negative"].groupby("d").size().reindex(range(n_days), fill_value=0).values == 0).astype(float)
for k in [1, 2, 3, 4, 5, 10, 20]:
    f_d[f"rd_lag{k}"] = pd.Series(rday).shift(k).values
f_d["r19_prev"] = pd.Series(r19).shift(1).values
f_d["r18_prev"] = pd.Series(r18).shift(1).values
f_d["r17_prev"] = pd.Series(r17).shift(1).values
f_d["late3"] = (0.25*f_d["r17_prev"] + 0.5*f_d["r18_prev"] + f_d["r19_prev"]) / 1.75
f_d["d_dev60"] = d_dev60
f_d["d_dev20"] = (d_open - pd.Series(d_open).rolling(20).mean().shift(1).values) / pd.Series(d_open).rolling(20).mean().shift(1).values
f_d["d_vol5"] = pd.Series(rday).rolling(5).std().shift(1).values
f_d["d_vol20"] = pd.Series(rday).rolling(20).std().shift(1).values
d_high = np.array([h["high"].values[bi:bi+12].max() for bi in d_idx])
d_low = np.array([h["low"].values[bi:bi+12].min() for bi in d_idx])
f_d["prev_clv"] = pd.Series((d_close - d_low) / (d_high - d_low + 1e-9)).shift(1).values
f_d["prev_rng"] = pd.Series((d_high - d_low) / d_open).shift(1).values
f_d["prev_vol"] = pd.Series([vols[bi:bi+12].sum() for bi in d_idx]).shift(1).values
f_d["prev_spr"] = pd.Series([sprs[bi:bi+12].mean() for bi in d_idx]).shift(1).values
f_d["dow"] = dows
f_d["dom"] = doms
f_d["fri_ene_s"] = (dows == 4) * f_d["ENER_pre_s"]
f_d["thu_rd2"] = (dows == 3) * f_d["rd_lag2"]
f_d["tot_ov_news"] = n_in[n_in.window.isin(["after_close", "pre_open"])].groupby("d").size().reindex(range(n_days), fill_value=0).values
f_d["tot_ov_sgn"] = n_in[n_in.window.isin(["after_close", "pre_open"])].groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).values
print(f"\n  Daily feature count: {f_d.shape[1]}")

splits_d = [
    ("2025->2026", years==2025, years==2026),
    ("2026->2025", years==2026, years==2025),
    ("21-24->25-26", (years>=2021)&(years<=2024), years>=2025),
]
print("  [DAILY rday (all features)]")
for sp_nm, tr_m, te_m in splits_d:
    valid = f_d.notna().all(axis=1).values
    tr, te = tr_m & valid, te_m & valid
    X_tr, y_tr = f_d.loc[tr].values, rday[tr]
    X_te, y_te = f_d.loc[te].values, rday[te]
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr); X_te_s = sc.transform(X_te)
    rg = Ridge(alpha=500.0).fit(X_tr_s, y_tr)
    pr_rg = rg.predict(X_te_s)
    r_rg, p_rg = stats.pearsonr(pr_rg, y_te)
    g_rg = (np.sign(pr_rg) * y_te).mean() * 1e4
    gb = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.04, max_iter=80,
                                       min_samples_leaf=25, l2_regularization=10.0, random_state=42)
    gb.fit(X_tr, y_tr)
    pr_gb = gb.predict(X_te)
    r_gb, p_gb = stats.pearsonr(pr_gb, y_te)
    g_gb = (np.sign(pr_gb) * y_te).mean() * 1e4
    top_i = np.argsort(-np.abs(rg.coef_))[:5]
    top_str = ", ".join(f"{f_d.columns[j]}:{rg.coef_[j]*1e4:+.1f}" for j in top_i)
    print(f"    {sp_nm:12s} | Ridge r={r_rg:+.3f}(p={p_rg:.3f}, g={g_rg:+.1f}bp) | HGB r={r_gb:+.3f}(p={p_gb:.3f}, g={g_gb:+.1f}bp) | top=[{top_str}]")

# Also check daily ML WITHOUT fri_ene_s / rd_lag2 / d_dev60 to see if ANY hidden feature exists!
drop_known = {"fri_ene_s", "ENER_pre_s", "ENER_pre_ws", "ENER_pre_cnt", "ENER_pre_p0", "ENER_pre_n0",
              "rd_lag2", "thu_rd2", "d_dev60", "d_dev20", "r19_prev", "late3"}
keep_cols = [c for c in f_d.columns if c not in drop_known]
print("  [DAILY rday (EXCLUDING known signals - hunt for hidden 2025-26 rules)]")
for sp_nm, tr_m, te_m in splits_d[:2]:
    valid = f_d[keep_cols].notna().all(axis=1).values
    tr, te = tr_m & valid, te_m & valid
    X_tr, y_tr = f_d.loc[tr, keep_cols].values, rday[tr]
    X_te, y_te = f_d.loc[te, keep_cols].values, rday[te]
    sc = StandardScaler()
    rg = Ridge(alpha=500.0).fit(sc.fit_transform(X_tr), y_tr)
    pr_rg = rg.predict(sc.transform(X_te))
    r_rg, p_rg = stats.pearsonr(pr_rg, y_te)
    gb = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.04, max_iter=80,
                                       min_samples_leaf=25, l2_regularization=10.0, random_state=42).fit(X_tr, y_tr)
    pr_gb = gb.predict(X_te)
    r_gb, p_gb = stats.pearsonr(pr_gb, y_te)
    print(f"    {sp_nm:12s} | Ridge r={r_rg:+.3f}(p={p_rg:.3f}) | HGB r={r_gb:+.3f}(p={p_gb:.3f})")

# --- Plot verification figure ---
fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
for ax, mat, ttl in [
    (axes[0,0], mat_21, "Trend NET SR (2021-24)\n(+ = trend, - = Inv)"),
    (axes[0,1], mat_25, "Trend NET SR (2025)\n(+ = trend, - = Inv)"),
    (axes[0,2], mat_26, "Trend NET SR (2026)\n(+ = trend, - = Inv)"),
]:
    im = ax.imshow(mat, cmap="RdBu", vmin=-2.0, vmax=2.0, aspect="auto")
    ax.set_xticks(range(len(slows))); ax.set_xticklabels(slows, fontsize=7, rotation=45)
    ax.set_yticks(range(len(fasts))); ax.set_yticklabels(fasts, fontsize=7)
    ax.set_title(ttl, fontsize=10); ax.set_xlabel("Slow (h)"); ax.set_ylabel("Fast (h)")
    plt.colorbar(im, ax=ax, shrink=0.8)

# Hourly ACF 1..72
lags = np.arange(1, 73)
axes[1,0].plot(lags, acf25, lw=1.1, label="2025", alpha=0.85)
axes[1,0].plot(lags, acf26, lw=1.1, label="2026", alpha=0.85)
axes[1,0].axhline(0, color="k", lw=0.7)
axes[1,0].axhline(1.96/np.sqrt(3120), color="gray", ls="--", lw=0.7)
axes[1,0].axhline(-1.96/np.sqrt(3120), color="gray", ls="--", lw=0.7)
axes[1,0].set_title("Hourly Return ACF (lags 1..72)"); axes[1,0].set_xlabel("Lag (h)"); axes[1,0].legend(fontsize=8)

# Tue->Thu lag-2 by weekday
x = np.arange(5); w = 0.36
axes[1,1].bar(x - w/2, dow_corrs_21, w, label="2021-24 resid")
axes[1,1].bar(x + w/2, dow_corrs_25, w, label="2025-26 raw")
axes[1,1].axhline(0, color="k", lw=0.7)
axes[1,1].set_xticks(x); axes[1,1].set_xticklabels([f"{wd_names[(d-2)%5]}->{wd_names[d]}" for d in range(5)], fontsize=8)
axes[1,1].set_title("Daily Lag-2 Corr by Weekday"); axes[1,1].legend(fontsize=8)

# sp_rel quintiles lag-1
x2 = np.arange(len(sp_q_lbls))
axes[1,2].bar(x2 - w/2, sp_q_21, w, label="2021-24")
axes[1,2].bar(x2 + w/2, sp_q_25, w, label="2025-26")
axes[1,2].axhline(0, color="k", lw=0.7)
axes[1,2].set_xticks(x2); axes[1,2].set_xticklabels(sp_q_lbls, fontsize=7.5, rotation=20)
axes[1,2].set_title("Hourly Lag-1 Corr by Relative Spread"); axes[1,2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT / "verify_text2_plateaus.png", dpi=140)
print(f"\nSaved {OUT / 'verify_text2_plateaus.png'}")
