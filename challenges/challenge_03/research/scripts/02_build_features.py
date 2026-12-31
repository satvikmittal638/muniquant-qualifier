"""Step 2: Build comprehensive, strictly causal, zero-lookahead feature matrix for Challenge 3.

Polite CPU budget: uses <= 4 threads so other processes on the system are undisturbed.
Saves directly to `challenges/challenge_03/research/artifacts/` for reuse by other agents:
- `chall3_features.pkl` (full feature matrix, indexed by hourly timestamp)
- `feature_catalog.json` (family, live_safe flag, formula/rationale for EVERY feature)
- `chall3_targets.npz` (forward returns H=1,3,6,12,24,48,120 in bp + split indices)
"""

from __future__ import annotations

import json
import math
import os
import time
import warnings
from itertools import permutations
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "challenges/challenge_03"
OUT = ROOT / "challenges/challenge_03/research/artifacts"
OUT.mkdir(parents=True, exist_ok=True)

t0 = time.time()
print("=== LOADING CHALLENGE 3 DATA ===")
h = pd.read_csv(DATA / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).set_index("timestamp")
news = pd.read_csv(DATA / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])

opens = h["open"].to_numpy(float)
highs = h["high"].to_numpy(float)
lows = h["low"].to_numpy(float)
closes = h["close"].to_numpy(float)
vols = h["volume_lots"].to_numpy(float)
sprs = h["avg_spread_usd"].to_numpy(float)
idx = h.index
N = len(h)
SEAL = N - 2040  # final 170 trading days strictly unseen (2026-04-24 .. 2026-12-17)
starts = list(range(SEAL - 6 * 2040, N, 2040))  # 6 DEV folds + 1 SEALED fold! (starts[0] = 4512)
# Ensure starts[0] >= 2400 warmup
starts = [s for s in starts if s >= 2400]
print(f"  N={N}, SEAL={SEAL} ({idx[SEAL]}), DEV folds={len(starts)-1}, starts[0]={starts[0]} ({idx[starts[0]]})")

# Strictly causal shifted closed-bar series (bar i sees ONLY bars <= i-1!)
c_s = pd.Series(closes, index=idx).shift(1)
o_s = pd.Series(opens, index=idx).shift(1)
h_s = pd.Series(highs, index=idx).shift(1)
l_s = pd.Series(lows, index=idx).shift(1)
v_s = pd.Series(vols, index=idx).shift(1)
sp_s = pd.Series(sprs, index=idx).shift(1)

log_c = np.log(c_s)
log_o = np.log(o_s)
log_h = np.log(h_s)
log_l = np.log(l_s)
r1 = log_c.diff()
r1_bp = r1 * 1e4
r_oc = log_c - log_o
r_gap = log_o - log_c.shift(1)
bar_hour = pd.Series(idx.hour, index=idx)
prev_hour = bar_hour.shift(1)

# Forward targets (entry open[i], exit close[i + H - 1], in bp)
targets = {}
for H in (1, 3, 6, 12, 24, 48, 120):
    targets[f"y{H}"] = ((pd.Series(closes).shift(1 - H) / pd.Series(opens) - 1.0) * 1e4).to_numpy()
y12 = targets["y12"]

FAM: dict[str, pd.DataFrame] = {}
META: dict[str, dict] = {}


def reg(col: str, family: str, live_safe: bool, rationale: str) -> None:
    META[col] = dict(family=family, live_safe=live_safe, rationale=rationale)


def rz(s: pd.Series, w: int = 240, mp: int = 60) -> pd.Series:
    return (s - s.rolling(w, min_periods=mp).mean()) / s.rolling(w, min_periods=mp).std().replace(0, np.nan)


def rsi(s: pd.Series, n: int) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0.0).ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    dn = (-d.clip(upper=0.0)).ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    return 100.0 - 100.0 / (1.0 + up / dn.replace(0, np.nan))


def rolling_ols(lc: pd.Series, w: int) -> tuple[pd.Series, pd.Series]:
    x = np.arange(w, dtype=float)
    xm = x.mean(); xc = x - xm; sxx = float(np.sum(xc ** 2))
    arr = lc.to_numpy(float); n = len(arr)
    slope = np.full(n, np.nan); residz = np.full(n, np.nan)
    if n >= w:
        win = np.lib.stride_tricks.sliding_window_view(arr, w)
        ok = np.all(np.isfinite(win), axis=1)
        ym = np.mean(win[ok], axis=1)
        sl = win[ok] @ (xc / sxx)
        res_mat = win[ok] - (ym[:, None] + sl[:, None] * xc[None, :])
        rsd = np.maximum(np.std(res_mat, axis=1, ddof=1), 1e-8)
        ix = np.flatnonzero(ok) + (w - 1)
        slope[ix] = sl * 1e4
        residz[ix] = (win[ok, -1] - (ym + sl * (w - 1 - xm))) / rsd
    return pd.Series(slope, index=lc.index), pd.Series(residz, index=lc.index)


# ==============================================================================
# 1. SHORT_MOM (live-safe: VR peaks at 1.185 at 12h-24h!)
# ==============================================================================
print("[1/9] SHORT_MOM...", flush=True)
sm = pd.DataFrame(index=idx)
rvol_60 = r1_bp.rolling(60, min_periods=20).std().replace(0, np.nan)
rvol_240 = r1_bp.rolling(240, min_periods=60).std().replace(0, np.nan)
vr_60_240 = rvol_60 / rvol_240

for k in (1, 2, 3, 6, 12, 24):
    sm[f"mom_{k}"] = (log_c - log_c.shift(k)) * 1e4
    reg(f"mom_{k}", "SHORT_MOM", True, f"Raw {k}h log return; exploits Chall3 VR>1 short-term continuation (VR12=1.185).")
    if k >= 2:
        sm[f"zmom_{k}"] = sm[f"mom_{k}"] / (rvol_60 * math.sqrt(k)).replace(0, np.nan)
        reg(f"zmom_{k}", "SHORT_MOM", True, f"Vol-scaled {k}h return neutralizing 2022 high-vol vs 2023 calm-vol shifts.")
for lag in (1, 2, 3, 4, 5, 6):
    sm[f"rlag_{lag}"] = r1_bp.shift(lag - 1)
    reg(f"rlag_{lag}", "SHORT_MOM", True, f"Closed bar return lag {lag}; raw ACF(1..5) is positive (t1=+3.26, t2=+3.17, t5=+3.08).")

# 08:00 opening move (note: decayed in 2025-26 — add adaptive rolling corr gate too!)
is_08_prev = (prev_hour == 8)
open_r = r1_bp.where(is_08_prev).ffill().where(idx.hour != 8, 0.0)
sm["open_08_r"] = open_r
sm["open_08_z_rvol"] = open_r / rvol_240.replace(0, np.nan)
sm["open_x_vr"] = sm["open_08_z_rvol"] * (vr_60_240 < 1.2).astype(float)
for c, rt in [("open_08_r", "08:00 overnight bar return carried through 09..19."),
              ("open_08_z_rvol", "Vol-scaled 08:00 overnight move (live-safe substitute for Parkinson)."),
              ("open_x_vr", "Vol-gated 08:00 continuation.")]:
    reg(c, "SHORT_MOM", True, rt)

# Adaptive rolling 1h/6h autocorrelation × return (adapts if short-term momentum strengthens or fades!)
acf1_720 = r1_bp.rolling(720, min_periods=120).corr(r1_bp.shift(1)).fillna(0.0)
sm["mom6_x_acf1_adapt"] = sm["zmom_6"] * acf1_720.clip(-0.15, 0.25)
sm["rlag1_x_acf1_adapt"] = (sm["rlag_1"] / rvol_60) * acf1_720.clip(-0.15, 0.25)
reg("mom6_x_acf1_adapt", "SHORT_MOM", True, "6h z-momentum gated by trailing 60d ACF(1) — auto-scales down if persistence decays.")
reg("rlag1_x_acf1_adapt", "SHORT_MOM", True, "1h z-return gated by trailing 60d ACF(1).")

# Efficiency ratio & oscillators & VWAP
for k in (6, 12, 24):
    path_k = r1_bp.abs().rolling(k, min_periods=max(3, k // 2)).sum().replace(0, np.nan)
    sm[f"eff_{k}"] = sm[f"mom_{k}"].abs() / path_k
    reg(f"eff_{k}", "SHORT_MOM", True, f"Kaufman {k}h efficiency ratio: clean drift (≈1) vs chop (≈0).")
sm["mom6_x_eff6"] = sm["zmom_6"] * sm["eff_6"]
sm["mom12_x_eff12"] = sm["zmom_12"] * sm["eff_12"]
reg("mom6_x_eff6", "SHORT_MOM", True, "6h momentum conditioned on path efficiency.")
reg("mom12_x_eff12", "SHORT_MOM", True, "12h momentum conditioned on path efficiency.")

sm["rsi_14"] = rsi(c_s, 14)
sm["macd_fast"] = (c_s.ewm(span=12, adjust=False).mean() - c_s.ewm(span=26, adjust=False).mean()) / c_s * 1e4
pv = c_s * v_s.clip(lower=0.0)
vwap24 = pv.rolling(24, min_periods=6).sum() / v_s.clip(lower=0.0).rolling(24, min_periods=6).sum().replace(0, np.nan)
sm["vwap_z_24"] = (c_s - vwap24) / (c_s * rvol_60 / 1e4).replace(0, np.nan)
for c, rt in [("rsi_14", "Short 14h Wilder RSI."),
              ("macd_fast", "MACD(12,26) normalized in bp."),
              ("vwap_z_24", "2-day volume-weighted equilibrium deviation.")]:
    reg(c, "SHORT_MOM", True, rt)
FAM["SHORT_MOM"] = sm.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# ==============================================================================
# 2. LONG_MR (live-safe: VR plunges to 0.448 at 100d, past480->H480 = -0.343!)
# ==============================================================================
print("[2/9] LONG_MR...", flush=True)
lm = pd.DataFrame(index=idx)
skew_240 = r1_bp.rolling(240, min_periods=60).skew().fillna(0.0)
vr_c = vr_60_240.fillna(1.0)

for d in (5, 10, 15, 20, 30, 40, 60, 80, 120):
    w = d * 12
    mu = c_s.rolling(w, min_periods=max(12, w // 3)).mean()
    sd = c_s.rolling(w, min_periods=max(12, w // 3)).std().replace(0, np.nan)
    lm[f"dist_sma_{d}d"] = (c_s / mu - 1.0) * 1e4
    lm[f"z_sma_{d}d"] = (c_s - mu) / sd
    reg(f"dist_sma_{d}d", "LONG_MR", True, f"Raw bp distance from {d}d SMA; captures Chall3 long-horizon mean reversion.")
    reg(f"z_sma_{d}d", "LONG_MR", True, f"Vol-normalized {d}d SMA z-score (VR plunges below 0.70 past 60d).")

for d in (5, 10, 20, 40, 60, 100):
    w = d * 12
    lo = c_s.rolling(w, min_periods=max(12, w // 3)).min()
    hi = c_s.rolling(w, min_periods=max(12, w // 3)).max()
    lm[f"donch_{d}d"] = (c_s - lo) / (hi - lo).replace(0, np.nan) - 0.5
    lm[f"rank_{d}d"] = c_s.rolling(w, min_periods=max(12, w // 3)).rank(pct=True) - 0.5
    reg(f"donch_{d}d", "LONG_MR", True, f"Outlier-robust {d}d Donchian range position.")
    reg(f"rank_{d}d", "LONG_MR", True, f"Non-parametric {d}d percentile rank.")

for d in (20, 40, 60, 120):
    sl, rsd = rolling_ols(log_c, d * 12)
    lm[f"ols_slope_{d}d"] = sl
    lm[f"ols_residz_{d}d"] = rsd
    reg(f"ols_slope_{d}d", "LONG_MR", True, f"{d}d linear trend slope (fades exhausted multi-month trends).")
    reg(f"ols_residz_{d}d", "LONG_MR", True, f"{d}d detrended residual z-score (swing around trend).")

for k in (60, 120, 240, 480, 720, 960):
    lm[f"mom_{k}"] = (log_c - log_c.shift(k)) * 1e4
    lm[f"zmom_{k}"] = lm[f"mom_{k}"] / (rvol_240 * math.sqrt(k)).replace(0, np.nan)
    reg(f"mom_{k}", "LONG_MR", True, f"Raw {k}h ({k//12}d) return; past_480 strongly mean-reverts (corr=-0.069 at H12, -0.343 at H480).")
    reg(f"zmom_{k}", "LONG_MR", True, f"Vol-scaled {k}h ({k//12}d) return.")

# Vol-gated & skew-conditioned mean reversion at multiple horizons (20d, 40d, 60d!)
for d in (20, 40, 60):
    lm[f"z{d}_x_lowvol"] = lm[f"z_sma_{d}d"] * (vr_c < 1.2).astype(float)
    lm[f"z{d}_inv_vr"] = lm[f"z_sma_{d}d"] / vr_c.clip(lower=0.4, upper=4.0)
    lm[f"z{d}_x_skew"] = lm[f"z_sma_{d}d"] * skew_240.clip(-3.0, 3.0)
    reg(f"z{d}_x_lowvol", "LONG_MR", True, f"{d}d z-score gated to calm vol (vr<1.2); pauses MR during trend spikes.")
    reg(f"z{d}_inv_vr", "LONG_MR", True, f"{d}d z-score smoothly scaled by 1/vr.")
    reg(f"z{d}_x_skew", "LONG_MR", True, f"{d}d z-score interacted with return skewness (panic vs squeeze).")

lm["rsi_60"] = rsi(c_s, 60)
lm["rsi_240"] = rsi(c_s, 240)
lm["macd_slow"] = (c_s.ewm(span=48, adjust=False).mean() - c_s.ewm(span=120, adjust=False).mean()) / c_s * 1e4
vwap240 = pv.rolling(240, min_periods=60).sum() / v_s.clip(lower=0.0).rolling(240, min_periods=60).sum().replace(0, np.nan)
lm["vwap_z_240"] = (c_s - vwap240) / (c_s * rvol_240 / 1e4).replace(0, np.nan)
# Horizon-crossover: short momentum minus long overextension (Chall3 VR signature!)
lm["mom6_minus_z40"] = sm["zmom_6"] - lm["z_sma_40d"]
for c, rt in [("rsi_60", "5-day Wilder RSI."), ("rsi_240", "20-day Wilder RSI."),
              ("macd_slow", "MACD(48,120) normalized in bp."), ("vwap_z_240", "20-day VWAP z-score."),
              ("mom6_minus_z40", "Composite Chall3 VR signature: ride 6h momentum while fading 40d stretch.")]:
    reg(c, "LONG_MR", True, rt)
FAM["LONG_MR"] = lm.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# ==============================================================================
# 3. VOL_GEOM_LIVE (100% live-safe volatility, tails, Aroon, ACF, Ulcer)
# ==============================================================================
print("[3/9] VOL_GEOM_LIVE & VOL_OHLC_SPREAD...", flush=True)
vl = pd.DataFrame(index=idx)
vl["rvol_60"] = rvol_60
vl["rvol_240"] = rvol_240
vl["vr_60_240"] = vr_60_240
vl["vol_of_vol_120"] = rvol_60.rolling(120, min_periods=40).std() / rvol_60.rolling(120, min_periods=40).mean().replace(0, np.nan)
vl["skew_240"] = skew_240
vl["kurt_240"] = r1_bp.rolling(240, min_periods=60).kurt()
sd60d = c_s.rolling(720, min_periods=240).std()
mu60d = c_s.rolling(720, min_periods=240).mean()
vl["bb_bw_60d"] = (4.0 * sd60d / mu60d.replace(0, np.nan)) * 1e4
rv1d = r1.pow(2).rolling(12, min_periods=6).mean().apply(np.sqrt) * 1e4
rv5d = r1.pow(2).rolling(60, min_periods=20).mean().apply(np.sqrt) * 1e4
rv20d = r1.pow(2).rolling(240, min_periods=60).mean().apply(np.sqrt) * 1e4
rv60d = r1.pow(2).rolling(720, min_periods=120).mean().apply(np.sqrt) * 1e4
vl["har_d_over_m"] = np.log((rv1d + 1e-4) / (rv20d + 1e-4))
vl["har_w_over_q"] = np.log((rv5d + 1e-4) / (rv60d + 1e-4))
vl["har_curv"] = np.log(rv5d + 1e-4) - 2.0 * np.log(rv20d + 1e-4) + np.log(rv60d + 1e-4)

for w in (120, 240, 480):
    q95 = r1.rolling(w, min_periods=w // 2).quantile(0.95)
    q05 = r1.rolling(w, min_periods=w // 2).quantile(0.05).abs().replace(0, np.nan)
    vl[f"tail_ratio_{w}"] = np.log((q95 + 1e-6) / (q05 + 1e-6))
    up_v = np.sqrt(r1.clip(lower=0.0).pow(2).rolling(w, min_periods=w // 2).mean())
    dn_v = np.sqrt(r1.clip(upper=0.0).pow(2).rolling(w, min_periods=w // 2).mean())
    vl[f"semivol_asym_{w}"] = (up_v - dn_v) / (up_v + dn_v + 1e-12)
    rmax = c_s.rolling(w, min_periods=w // 2).max()
    dd = (c_s / rmax - 1.0) * 100.0
    vl[f"ulcer_{w}"] = np.sqrt((dd ** 2).rolling(w, min_periods=w // 2).mean())
    vl[f"dd_cur_{w}"] = dd
    if w in (120, 240):
        vl[f"aroon_up_{w}"] = c_s.rolling(w, min_periods=w // 2).apply(lambda a: (len(a) - 1 - np.argmax(a)) / len(a), raw=True)
        vl[f"aroon_dn_{w}"] = c_s.rolling(w, min_periods=w // 2).apply(lambda a: (len(a) - 1 - np.argmin(a)) / len(a), raw=True)
        vl[f"aroon_osc_{w}"] = vl[f"aroon_dn_{w}"] - vl[f"aroon_up_{w}"]

r_sgn = np.sign(r1)
for lag in (1, 2, 3, 6, 12):
    vl[f"acf_r_l{lag}_w240"] = r1.rolling(240, min_periods=80).corr(r1.shift(lag))
vl["acf_absr_l1_w240"] = r1.abs().rolling(240, min_periods=80).corr(r1.abs().shift(1))
vl["acf_sgn_l1_w240"] = r_sgn.rolling(240, min_periods=80).corr(r_sgn.shift(1))
vl["acf_sgn_l1_w480"] = r_sgn.rolling(480, min_periods=120).corr(r_sgn.shift(1))
for c in vl.columns:
    reg(c, "VOL_GEOM_LIVE", True, f"Live-safe close-only volatility/geometry/tail/ACF metric ({c}).")
FAM["VOL_GEOM_LIVE"] = vl.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# OHLC + Spread family (EXPLICITLY live_safe=False because live WS only sends mid + volume!)
vo = pd.DataFrame(index=idx)
pk_bar = (log_h - log_l) ** 2 / (4.0 * math.log(2.0))
rs_bar = ((log_h - log_c) * (log_h - log_o) + (log_l - log_c) * (log_l - log_o)).clip(lower=0.0)
for w in (60, 240, 720):
    pk_v = np.sqrt(pk_bar.rolling(w, min_periods=max(15, w // 3)).mean()) * 1e4
    rs_v = np.sqrt(rs_bar.rolling(w, min_periods=max(15, w // 3)).mean()) * 1e4
    k_yz = 0.34 / (1.34 + (w + 1.0) / max(w - 1.0, 1.0))
    sig_o2 = r_gap.rolling(w, min_periods=max(15, w // 3)).var()
    sig_c2 = r_oc.rolling(w, min_periods=max(15, w // 3)).var()
    sig_rs2 = rs_bar.rolling(w, min_periods=max(15, w // 3)).mean()
    yz_v = np.sqrt((sig_o2 + k_yz * sig_c2 + (1.0 - k_yz) * sig_rs2).clip(lower=0.0)) * 1e4
    cc_v = r1.rolling(w, min_periods=max(15, w // 3)).std().replace(0, np.nan) * 1e4
    vo[f"pk_{w}"] = pk_v
    vo[f"rs_{w}"] = rs_v
    vo[f"yz_{w}"] = yz_v
    vo[f"yz_over_cc_{w}"] = yz_v / cc_v
    vo[f"pk_over_cc_{w}"] = pk_v / cc_v
vo["yz_slope_60_240"] = np.log((vo["yz_60"] + 1e-4) / (vo["yz_240"] + 1e-4))
vo["yz_slope_60_720"] = np.log((vo["yz_60"] + 1e-4) / (vo["yz_720"] + 1e-4))
vo["yz_curv"] = np.log(vo["yz_60"] + 1e-4) - 2.0 * np.log(vo["yz_240"] + 1e-4) + np.log(vo["yz_720"] + 1e-4)
vo["open_08_z_pk"] = open_r / vo["pk_240"].replace(0, np.nan)

# Relative hour-of-day volume (live-safe!) vs spread (NOT live-safe!)
log_v = np.log1p(v_s.clip(lower=0.0))
log_sp = np.log(sp_s.clip(lower=0.1))
rel_v = np.zeros(N); rel_sp = np.zeros(N)
for hr in sorted(idx.hour.unique()):
    m = (idx.hour == hr)
    rel_v[m] = (log_v[m] - log_v[m].rolling(20, min_periods=5).median()).fillna(0.0).to_numpy()
    rel_sp[m] = (log_sp[m] - log_sp[m].rolling(20, min_periods=5).median()).fillna(0.0).to_numpy()
vo["rel_spr_hod"] = rel_sp
vo["rel_spr_hod_ewm6"] = pd.Series(rel_sp, index=idx).ewm(span=6).mean()
rng = (h_s - l_s).replace(0, np.nan)
vo["clv"] = ((c_s - l_s) - (h_s - c_s)) / rng
vo["clv_ewm12"] = vo["clv"].ewm(span=12).mean()
vo["wick_asym"] = ((np.minimum(o_s, c_s) - l_s) - (h_s - np.maximum(o_s, c_s))) / rng
vo["wick_asym_ewm12"] = vo["wick_asym"].ewm(span=12).mean()
vo["wq_alpha2_12"] = -log_v.diff(2).rolling(12, min_periods=6).corr(r_oc)
vo["wq_alpha6_12"] = -o_s.rolling(12, min_periods=6).corr(v_s)
vo["wq_alpha6_36"] = -o_s.rolling(36, min_periods=12).corr(v_s)
vo["wq_alpha35"] = v_s.rolling(32, min_periods=10).rank(pct=True) * (1.0 - (c_s + h_s - l_s).rolling(16, min_periods=8).rank(pct=True))
for c in vo.columns:
    reg(c, "VOL_OHLC_SPREAD", False, f"Historical-only OHLC/spread feature ({c}); NOT sent directly on live WS ticks.")
FAM["VOL_OHLC_SPREAD"] = vo.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# ==============================================================================
# 4. FRACDIFF (live-safe)
# ==============================================================================
print("[4/9] FRACDIFF...", flush=True)
def fracdiff_weights(d: float, thresh: float = 2e-4, max_k: int = 360) -> np.ndarray:
    w = [1.0]
    for k in range(1, max_k):
        wk = -w[-1] * (d - k + 1.0) / k
        if abs(wk) < thresh: break
        w.append(wk)
    return np.array(w[::-1], dtype=float)

def apply_fracdiff(arr: np.ndarray, d: float) -> np.ndarray:
    w = fracdiff_weights(d)
    L = len(w); out = np.full(len(arr), np.nan)
    v = np.where(np.isfinite(arr))[0]
    if len(v) >= L:
        f = v[0]
        out[f + L - 1:] = np.convolve(arr[f:], w[::-1], mode="valid")
    return out

fd = pd.DataFrame(index=idx)
lc_arr = log_c.to_numpy(float)
for d_val in (0.20, 0.35, 0.50, 0.65):
    s = pd.Series(apply_fracdiff(lc_arr, d_val), index=idx)
    t = f"{int(round(d_val * 100)):02d}"
    fd[f"fd_z60_d{t}"] = rz(s, 60, 20)
    fd[f"fd_z240_d{t}"] = rz(s, 240, 60)
    fd[f"fd_vel12_d{t}"] = rz(s.diff(12), 240, 60)
fd["fd_curv_20_65"] = fd["fd_z240_d20"] - fd["fd_z240_d65"]
fd["fd_d35_x_lowvol"] = fd["fd_z240_d35"] * (vr_c < 1.2).astype(float)
for c in fd.columns:
    reg(c, "FRACDIFF", True, f"Lopez de Prado fractional differentiation feature ({c}); preserves memory while stationary.")
FAM["FRACDIFF"] = fd.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# ==============================================================================
# 5. STATE_SPACE: Kalman LLT + CUSUM + Expanding 3-state GMM (live-safe)
# ==============================================================================
print("[5/9] STATE_SPACE (Kalman, CUSUM, Expanding GMM)...", flush=True)
def kalman_llt(y: np.ndarray, q_l: float, q_s: float, r_o: float):
    n = len(y); sl = np.full(n, np.nan); iz = np.full(n, np.nan); rs = np.full(n, np.nan)
    x0 = x1 = p00 = p01 = p11 = 0.0; st = False
    for i in range(n):
        yi = float(y[i])
        if not math.isfinite(yi): continue
        if not st:
            x0, x1 = yi, 0.0; p00, p01, p11 = r_o, 0.0, q_s * 10.0; sl[i] = iz[i] = rs[i] = 0.0; st = True; continue
        xp0 = x0 + x1; xp1 = x1
        pp00 = p00 + 2 * p01 + p11 + q_l; pp01 = p01 + p11; pp11 = p11 + q_s
        inn = yi - xp0; S = pp00 + r_o; k0 = pp00 / S; k1 = pp01 / S
        x0 = xp0 + k0 * inn; x1 = xp1 + k1 * inn
        p00 = (1 - k0) * pp00; p01 = (1 - k0) * pp01; p11 = pp11 - k1 * pp01
        sl[i] = x1; iz[i] = inn / math.sqrt(max(S, 1e-12)); rs[i] = yi - x0
    return sl, iz, rs

ss = pd.DataFrame(index=idx)
r_std60 = r1.rolling(60, min_periods=20).std().to_numpy(float)
obs_var_med = float(np.nanmedian(r_std60[720:2160]) ** 2)
for tag, qm, rm in [("fast", 0.5, 2.0), ("mid", 0.1, 5.0), ("slow", 0.02, 20.0)]:
    sl, iz, rs = kalman_llt(lc_arr, obs_var_med * qm, obs_var_med * qm * 0.01, obs_var_med * rm)
    ss[f"kf_slope_{tag}"] = rz(pd.Series(sl, index=idx), 240, 60)
    ss[f"kf_innov_{tag}"] = pd.Series(iz, index=idx)
    ss[f"kf_resid_{tag}"] = rz(pd.Series(rs, index=idx), 240, 60)
ss["kf_slope_acc_fs"] = ss["kf_slope_fast"] - ss["kf_slope_slow"]
ss["kf_resid_slow_x_lowvol"] = ss["kf_resid_slow"] * (vr_c < 1.2).astype(float)

r_arr = r1.fillna(0.0).to_numpy(float)
rv60_raw = r1.rolling(60, min_periods=20).std().replace(0, np.nan).to_numpy(float)
for ks_, tag in [(0.25, "k025"), (0.50, "k050")]:
    sp_a = np.zeros(N); sm_a = np.zeros(N); sp = sm_ = 0.0
    for i in range(1, N):
        sig = rv60_raw[i]
        if not math.isfinite(sig) or sig <= 0: sp_a[i], sm_a[i] = sp, sm_; continue
        z = max(-6.0, min(6.0, r_arr[i] / sig))
        sp = max(0.0, sp + z - ks_) * 0.985
        sm_ = max(0.0, sm_ - z - ks_) * 0.985
        sp_a[i], sm_a[i] = sp, sm_
    ss[f"cusum_pos_{tag}"] = rz(pd.Series(sp_a, index=idx), 480, 60)
    ss[f"cusum_neg_{tag}"] = rz(pd.Series(sm_a, index=idx), 480, 60)
    ss[f"cusum_net_{tag}"] = pd.Series(sp_a - sm_a, index=idx) / 10.0

# Expanding causal 3-state GMM (strictly fit on [720, b0-12)!)
block_edges = list(range(2160, SEAL, 1260)) + [SEAL, N]
G_raw = vl[["rvol_60", "vr_60_240", "vol_of_vol_120"]].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
gmm_p = np.zeros((N, 3))
for b0, b1 in zip(block_edges[:-1], block_edges[1:]):
    sc = StandardScaler().fit(G_raw[720:b0 - 12])
    gm = GaussianMixture(n_components=3, covariance_type="full", random_state=42, n_init=3).fit(np.clip(sc.transform(G_raw[720:b0 - 12]), -5, 5))
    ord_s = np.argsort(gm.means_[:, 0])
    gmm_p[b0:b1] = gm.predict_proba(np.clip(sc.transform(G_raw[b0:b1]), -5, 5))[:, ord_s]
ss["gmm_p_calm"] = gmm_p[:, 0]
ss["gmm_p_mid"] = gmm_p[:, 1]
ss["gmm_p_stress"] = gmm_p[:, 2]
ss["gmm_calm_x_z20"] = (gmm_p[:, 0] - gmm_p[:, 2]) * lm["z_sma_20d"].fillna(0.0)
ss["gmm_calm_x_z40"] = (gmm_p[:, 0] - gmm_p[:, 2]) * lm["z_sma_40d"].fillna(0.0)
for c in ss.columns:
    reg(c, "STATE_SPACE", True, f"Causal state-space/change-point/GMM regime feature ({c}).")
FAM["STATE_SPACE"] = ss.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# ==============================================================================
# 6. ENTROPY_SPECTRAL (live-safe: PermEnt, Hurst, FFT PSD, Haar Wavelets)
# ==============================================================================
print("[6/9] ENTROPY_SPECTRAL...", flush=True)
def perm_ent_m3(arr: np.ndarray, win: int) -> np.ndarray:
    n = len(arr); out = np.full(n, np.nan)
    if n < win + 2: return out
    a0, a1, a2 = arr[:-2], arr[1:-1], arr[2:]
    ok = np.isfinite(a0) & np.isfinite(a1) & np.isfinite(a2)
    c01, c12, c02 = a0 <= a1, a1 <= a2, a0 <= a2
    code = np.full(n - 2, -1, dtype=int)
    code[ok & c01 & c12] = 0; code[ok & c01 & ~c12 & c02] = 1; code[ok & ~c01 & c02] = 2
    code[ok & c01 & ~c02] = 3; code[ok & ~c01 & ~c02 & c12] = 4; code[ok & ~c01 & ~c12] = 5
    oh = np.zeros((n, 6)); v = code >= 0; oh[np.flatnonzero(v) + 2, code[v]] = 1.0
    cs = np.vstack([np.zeros((1, 6)), np.cumsum(oh, axis=0)])
    cnt = cs[win:] - cs[:-win]; tot = cnt.sum(axis=1, keepdims=True)
    p = cnt / np.maximum(tot, 1.0)
    ent = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-12)), 0.0), axis=1) / math.log(6.0)
    out[win - 1:] = np.where(tot.ravel() > win * 0.8, ent, np.nan)
    return out

def vr_hurst(r: pd.Series, win: int) -> pd.Series:
    qs = [1, 2, 4, 8, 16]; lq = np.log(qs); lqc = lq - lq.mean(); den = float(np.sum(lqc ** 2))
    M = np.vstack([np.log(r.rolling(q, min_periods=q).sum().rolling(win, min_periods=win // 2).std().replace(0, np.nan)).to_numpy() for q in qs])
    return pd.Series((lqc[:, None] * M).sum(axis=0) / den, index=r.index)

def fft_feats(arr: np.ndarray, w: int):
    n = len(arr); lo = np.full(n, np.nan); hi = np.full(n, np.nan); en = np.full(n, np.nan); ce = np.full(n, np.nan)
    hann = np.hanning(w); freqs = np.fft.rfftfreq(w)[1:]
    win = np.lib.stride_tricks.sliding_window_view(arr, w)
    ok = np.all(np.isfinite(win), axis=1)
    seg = (win[ok] - win[ok].mean(axis=1, keepdims=True)) * hann[None, :]
    psd = np.abs(np.fft.rfft(seg, axis=1))[:, 1:] ** 2
    tot = psd.sum(axis=1, keepdims=True); good = tot.ravel() > 1e-18
    p = psd[good] / tot[good]; nf = p.shape[1]; b1, b2 = max(1, nf // 6), max(2, nf // 2)
    ix = np.flatnonzero(ok)[good] + (w - 1)
    lo[ix] = p[:, :b1].sum(axis=1); hi[ix] = p[:, b2:].sum(axis=1)
    en[ix] = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-12)), 0.0), axis=1) / math.log(nf)
    ce[ix] = (p @ freqs) / freqs.max()
    return lo, hi, en, ce

es = pd.DataFrame(index=idx)
es["perm_ent_r_w60"] = perm_ent_m3(r_arr, 60)
es["perm_ent_r_w240"] = perm_ent_m3(r_arr, 240)
es["perm_ent_px_w120"] = perm_ent_m3(lc_arr, 120)
es["perm_ent_ratio"] = es["perm_ent_r_w60"] / es["perm_ent_r_w240"].replace(0, np.nan)
es["hurst_vr_240"] = vr_hurst(r1, 240)
es["hurst_vr_480"] = vr_hurst(r1, 480)
es["hurst_x_z20"] = (0.5 - es["hurst_vr_240"].clip(0.1, 0.9)) * lm["z_sma_20d"].fillna(0.0)
for w_f in (64, 128):
    lo, hi, en, ce = fft_feats(r_arr, w_f)
    es[f"fft_low_{w_f}"] = lo; es[f"fft_hi_{w_f}"] = hi
    es[f"fft_ent_{w_f}"] = en; es[f"fft_cent_{w_f}"] = ce
es["fft_low_over_hi_128"] = np.log((es["fft_low_128"] + 1e-4) / (es["fft_hi_128"] + 1e-4))
he = {}
for sc_w, tag in [(1, "1h"), (2, "2h"), (4, "4h"), (8, "8h"), (16, "16h")]:
    dc = log_c.rolling(sc_w, min_periods=sc_w).mean() - log_c.shift(sc_w).rolling(sc_w, min_periods=sc_w).mean()
    es[f"haar_det_{tag}"] = rz(dc, 240, 60)
    he[tag] = (dc ** 2).rolling(120, min_periods=40).mean()
htot = sum(he.values()).replace(0, np.nan)
es["haar_share_1h"] = he["1h"] / htot
es["haar_share_16h"] = he["16h"] / htot
es["haar_slope_16_1"] = es["haar_share_16h"] - es["haar_share_1h"]
for c in es.columns:
    reg(c, "ENTROPY_SPECTRAL", True, f"Live-safe information-theory/fractal/frequency feature ({c}).")
FAM["ENTROPY_SPECTRAL"] = es.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# ==============================================================================
# 7. SESSION_TUG (live-safe: overnight vs intraday tug, relvol, clock, streaks)
# ==============================================================================
print("[7/9] SESSION_TUG...", flush=True)
st = pd.DataFrame(index=idx)
r_ov = r1 * is_08_prev.astype(float)
r_in = r1 * (1.0 - is_08_prev.astype(float))
for wd in (5, 10, 20, 60):
    w = wd * 12
    co = r_ov.rolling(w, min_periods=w // 2).sum() * 1e4
    ci = r_in.rolling(w, min_periods=w // 2).sum() * 1e4
    st[f"tug_ov_{wd}d"] = rz(co, 480, 60)
    st[f"tug_in_{wd}d"] = rz(ci, 480, 60)
    st[f"tug_diff_{wd}d"] = rz(co - ci, 480, 60)
st["hour_sin"] = np.sin(2 * np.pi * (idx.hour - 8) / 12.0)
st["hour_cos"] = np.cos(2 * np.pi * (idx.hour - 8) / 12.0)
st["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 5.0)
st["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 5.0)
st["is_08"] = (idx.hour == 8).astype(float)
st["is_19"] = (idx.hour == 19).astype(float)
st["is_mon"] = (idx.dayofweek == 0).astype(float)
st["rel_vol_hod"] = rel_v
st["rel_vol_hod_ewm6"] = pd.Series(rel_v, index=idx).ewm(span=6).mean()
st["r_x_relvol_ewm12"] = (r1_bp.fillna(0.0) * st["rel_vol_hod"]).ewm(span=12).mean()
sgn_a = np.sign(r1.fillna(0.0).to_numpy())
streak = np.zeros(N)
for i in range(1, N):
    if sgn_a[i] == 0: streak[i] = 0
    elif sgn_a[i] == np.sign(streak[i - 1]): streak[i] = streak[i - 1] + sgn_a[i]
    else: streak[i] = sgn_a[i]
st["streak_len"] = np.clip(streak, -10, 10)
st["streak_x_lowvol"] = st["streak_len"] * (vr_c < 1.2).astype(float)
for c in st.columns:
    reg(c, "SESSION_TUG", True, f"Live-safe session/overnight-tug/volume-surprise/streak feature ({c}).")
FAM["SESSION_TUG"] = st.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# ==============================================================================
# 8. NEWS_CAT_WINDOW_HAWKES (live-safe! KEY CHALL3 DISCOVERY: 70.5%/29.5% WINDOW BIAS!)
# ==============================================================================
print("[8/9] NEWS_CAT_WINDOW_HAWKES (all 9 cats × window surprise, rare-flips, Hawkes)...", flush=True)
bar_pos = pd.Series(np.arange(N), index=idx)
nw = news.copy()
nw["bidx"] = nw["tradable_from_bar"].map(bar_pos)
nw = nw.dropna(subset=["bidx"]).copy()
nw["bidx"] = nw["bidx"].astype(int)
nw = nw.sort_values("bidx").reset_index(drop=True)
nw["sgn"] = np.where(nw["sentiment"].str.lower() == "positive", 1.0, -1.0)
nw["val"] = nw["sgn"] * nw["strength"].astype(float)
nw["age_hrs"] = ((nw["tradable_from_bar"] - nw["timestamp"]).dt.total_seconds() / 3600.0).clip(0.0, 24.0)
nw["val_fresh"] = nw["val"] * np.exp(-nw["age_hrs"] / 6.0)
nw["val_sq"] = nw["sgn"] * (nw["strength"].astype(float) ** 2)
nw["val_strong"] = nw["sgn"] * (nw["strength"].astype(float) >= 0.65).astype(float)

# Strictly causal expanding baseline per (category, window) pair!
# CRITICAL Chall3 discovery: GEO is 7.4% pos after_close vs 50.9% pre_open; PROD is 92.2% pos pre_open vs 49.6% after_close!
nw["cw_base"] = 0.0
for _, grp in nw.groupby(["category", "window"]):
    nw.loc[grp.index, "cw_base"] = grp["val"].shift(1).expanding(min_periods=10).mean().fillna(0.0).to_numpy()
nw["sur_cw"] = nw["val"] - nw["cw_base"]

nw["cat_base"] = 0.0
for _, grp in nw.groupby("category"):
    nw.loc[grp.index, "cat_base"] = grp["val"].shift(1).expanding(min_periods=10).mean().fillna(0.0).to_numpy()
nw["sur_cat"] = nw["val"] - nw["cat_base"]

def _agg(mask, col="val", how="sum") -> pd.Series:
    arr = np.zeros(N, dtype=float)
    sub = nw[mask]
    if len(sub) > 0:
        g = sub.groupby("bidx")[col].sum() if how == "sum" else sub.groupby("bidx").size()
        arr[g.index.to_numpy()] = g.to_numpy(float)
    return pd.Series(arr, index=idx)

nd = pd.DataFrame(index=idx)
ALL_CATS = sorted(nw["category"].unique())
all_m = np.ones(len(nw), dtype=bool)
n_cnt = _agg(all_m, "val", "count")
n_net = _agg(all_m, "val")
pos_c = _agg(nw["sgn"] > 0, "val", "count")
neg_c = _agg(nw["sgn"] < 0, "val", "count")
nd["n_count"] = n_cnt
nd["n_net"] = n_net
nd["n_disagree"] = np.minimum(pos_c, neg_c)
reg("n_count", "NEWS_CAT_WINDOW", True, "Total eligible headlines at bar open (peaks at 08:00, mean=7.06).")
reg("n_net", "NEWS_CAT_WINDOW", True, "Net strength-weighted sentiment across all categories.")
reg("n_disagree", "NEWS_CAT_WINDOW", True, "Min(pos, neg) count — headline conflict intensity.")

# All 9 categories: raw val (h3, h12, h24) AND (cat, window)-centered surprise (h3, h12, h48, vel)!
cat_cnt_mat = np.zeros((N, len(ALL_CATS)))
for ci, cat in enumerate(ALL_CATS):
    sh = cat[:4].lower()
    raw_c = _agg(nw["category"] == cat, "val")
    sur_c = _agg(nw["category"] == cat, "sur_cw")
    cnt_c = _agg(nw["category"] == cat, "val", "count")
    cat_cnt_mat[:, ci] = cnt_c.to_numpy()
    nd[f"nc_{sh}_h3"] = raw_c.ewm(halflife=3, min_periods=1).mean()
    nd[f"nc_{sh}_h12"] = raw_c.ewm(halflife=12, min_periods=1).mean()
    nd[f"nc_{sh}_h24"] = raw_c.ewm(halflife=24, min_periods=1).mean()
    s3 = sur_c.ewm(halflife=3, min_periods=1).mean()
    s12 = sur_c.ewm(halflife=12, min_periods=1).mean()
    s48 = sur_c.ewm(halflife=48, min_periods=1).mean()
    nd[f"ncw_{sh}_h3"] = s3
    nd[f"ncw_{sh}_h12"] = s12
    nd[f"ncw_{sh}_h48"] = s48
    nd[f"ncw_{sh}_vel"] = s3 - s48
    for c_nm in (f"nc_{sh}_h3", f"nc_{sh}_h12", f"nc_{sh}_h24", f"ncw_{sh}_h3", f"ncw_{sh}_h12", f"ncw_{sh}_h48", f"ncw_{sh}_vel"):
        reg(c_nm, "NEWS_CAT_WINDOW", True, f"Category {cat} raw EWM or (cat,window)-centered surprise ({c_nm}).")

# Window-specific aggregate & Chall3-discovered key (category, window) streams!
for win in ("pre_open", "intraday", "after_close"):
    wsh = win[:3]
    rw = _agg(nw["window"] == win, "val")
    sw = _agg(nw["window"] == win, "sur_cw")
    nd[f"nw_{wsh}_raw"] = rw
    nd[f"nw_{wsh}_h3"] = rw.ewm(halflife=3, min_periods=1).mean()
    nd[f"nw_{wsh}_h12"] = rw.ewm(halflife=12, min_periods=1).mean()
    nd[f"nw_{wsh}_sur_h12"] = sw.ewm(halflife=12, min_periods=1).mean()
    for cn in (f"nw_{wsh}_raw", f"nw_{wsh}_h3", f"nw_{wsh}_h12", f"nw_{wsh}_sur_h12"):
        reg(cn, "NEWS_CAT_WINDOW", True, f"Window {win} aggregate raw/surprise stream ({cn}).")

# Specific (category, window) streams revealed by EDA (exact structural separation!)
cw_pairs = [
    ("MACRO", "pre_open", "mac_pre"),
    ("MACRO", "after_close", "mac_ac"),
    ("TRADE_POLICY", "pre_open", "trd_pre"),
    ("TRADE_POLICY", "after_close", "trd_ac"),
    ("TRADE_POLICY", "intraday", "trd_int"),
    ("PHYSICAL_DEMAND", "intraday", "phy_int"),
    ("PHYSICAL_DEMAND", "pre_open", "phy_pre"),
    ("INVENTORIES", "pre_open", "inv_pre"),
    ("PRODUCTION", "after_close", "prd_ac"),
    ("PRODUCTION", "pre_open", "prd_pre"),
    ("GEOPOLITICS", "after_close", "geo_ac"),
    ("GEOPOLITICS", "intraday", "geo_int"),
    ("GEOPOLITICS", "pre_open", "geo_pre"),
]
for cat, win, tag in cw_pairs:
    s_ = _agg((nw["category"] == cat) & (nw["window"] == win), "val")
    nd[f"cw_{tag}_h6"] = s_.ewm(halflife=6, min_periods=1).mean()
    nd[f"cw_{tag}_h24"] = s_.ewm(halflife=24, min_periods=1).mean()
    reg(f"cw_{tag}_h6", "NEWS_CAT_WINDOW", True, f"Window-isolated {cat}×{win} EWM(hl=6h).")
    reg(f"cw_{tag}_h24", "NEWS_CAT_WINDOW", True, f"Window-isolated {cat}×{win} EWM(hl=24h).")

# RARE-FLIP shock features (GEO after_close is 92.6% neg; PROD pre_open is 92.2% pos!)
nd["rare_geo_ac_pos"] = _agg((nw["category"] == "GEOPOLITICS") & (nw["window"] == "after_close") & (nw["sgn"] > 0), "strength").ewm(halflife=12).mean()
nd["rare_geo_int_pos"] = _agg((nw["category"] == "GEOPOLITICS") & (nw["window"] == "intraday") & (nw["sgn"] > 0), "strength").ewm(halflife=12).mean()
nd["rare_prd_pre_neg"] = _agg((nw["category"] == "PRODUCTION") & (nw["window"] == "pre_open") & (nw["sgn"] < 0), "strength").ewm(halflife=12).mean()
nd["rare_prd_int_neg"] = _agg((nw["category"] == "PRODUCTION") & (nw["window"] == "intraday") & (nw["sgn"] < 0), "strength").ewm(halflife=12).mean()
for c in ("rare_geo_ac_pos", "rare_geo_int_pos", "rare_prd_pre_neg", "rare_prd_int_neg"):
    reg(c, "NEWS_CAT_WINDOW", True, "Rare opposite-polarity shock inside a ~84-93% biased (category, window) background stream.")

# Hawkes intensity, burstiness, nonlinear strength, freshness, category entropy
hp = _agg(nw["sgn"] > 0, "val"); hn = _agg(nw["sgn"] < 0, "val").abs()
hsp = _agg(nw["sur_cw"] > 0, "sur_cw"); hsn = _agg(nw["sur_cw"] < 0, "sur_cw").abs()
for hl in (2, 8, 32):
    p_, n_ = hp.ewm(halflife=hl).mean(), hn.ewm(halflife=hl).mean()
    sp_, sn_ = hsp.ewm(halflife=hl).mean(), hsn.ewm(halflife=hl).mean()
    nd[f"hwk_net_h{hl}"] = p_ - n_
    nd[f"hwk_surnet_h{hl}"] = sp_ - sn_
    reg(f"hwk_net_h{hl}", "NEWS_CAT_WINDOW", True, f"Raw Hawkes net intensity hl={hl}h.")
    reg(f"hwk_surnet_h{hl}", "NEWS_CAT_WINDOW", True, f"(cat,window)-surprise Hawkes net intensity hl={hl}h.")
nd["hwk_burst"] = np.log((n_cnt.ewm(halflife=3).mean() + 0.05) / (n_cnt.ewm(halflife=48).mean() + 0.05))
nd["news_sq_h12"] = _agg(all_m, "val_sq").ewm(halflife=12).mean()
nd["news_strong_h12"] = _agg(all_m, "val_strong").ewm(halflife=12).mean()
nd["news_fresh_minus_raw"] = _agg(all_m, "val_fresh").ewm(halflife=6).mean() - (hp - hn).ewm(halflife=6).mean()
c24 = pd.DataFrame(cat_cnt_mat, index=idx).rolling(24, min_periods=1).sum().to_numpy()
cp = c24 / np.maximum(c24.sum(axis=1, keepdims=True), 1e-9)
nd["news_cat_entropy_24"] = -np.sum(np.where(cp > 0, cp * np.log(np.maximum(cp, 1e-12)), 0.0), axis=1) / math.log(len(ALL_CATS))
# Composite structural baskets (phys + macro + trade vs geo + prod_ac)
nd["news_trend_basket"] = (nd["ncw_phys_h12"] + nd["ncw_macr_h12"] + nd["ncw_trad_h12"]) / 3.0
nd["news_fade_basket"] = (nd["ncw_geop_h12"] + nd["cw_prd_ac_h24"]) / 2.0
nd["news_trend_minus_fade"] = nd["news_trend_basket"] - nd["news_fade_basket"]
nd["ac_x_pre_agree"] = nd["nw_aft_raw"] * nd["nw_pre_raw"]
nd["pre_minus_ac"] = nd["nw_pre_h12"] - nd["nw_aft_h12"]
# Exact news count of PROD_ac vs GEO_pre (tests if background arrival rate itself carries info)
nd["cnt_prd_ac_minus_geo_pre"] = (
    _agg((nw["category"] == "PRODUCTION") & (nw["window"] == "after_close"), "val", "count").ewm(halflife=24).mean()
    - _agg((nw["category"] == "GEOPOLITICS") & (nw["window"] == "pre_open"), "val", "count").ewm(halflife=24).mean()
)
for c in ("hwk_burst", "news_sq_h12", "news_strong_h12", "news_fresh_minus_raw", "news_cat_entropy_24",
          "news_trend_basket", "news_fade_basket", "news_trend_minus_fade", "ac_x_pre_agree", "pre_minus_ac", "cnt_prd_ac_minus_geo_pre"):
    reg(c, "NEWS_CAT_WINDOW", True, f"News structural/Hawkes/composite feature ({c}).")
FAM["NEWS_CAT_WINDOW"] = nd.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# ==============================================================================
# 9. MIXED_NEWS_PRICE (live-safe: news × volatility / z-score / Hurst / Kalman)
# ==============================================================================
print("[9/9] MIXED_NEWS_PRICE & NYANP_MULTI_KNN...", flush=True)
mx = pd.DataFrame(index=idx)
z20 = lm["z_sma_20d"].fillna(0.0)
z40 = lm["z_sma_40d"].fillna(0.0)
is_lv = (vr_c < 1.2).astype(float)
mx["phys_x_lowvol"] = nd["ncw_phys_h12"] * is_lv
mx["macr_x_lowvol"] = nd["ncw_macr_h12"] * is_lv
mx["trad_x_lowvol"] = nd["ncw_trad_h12"] * is_lv
mx["trend_news_x_lowvol"] = nd["news_trend_basket"] * is_lv
mx["trend_news_x_mom6"] = nd["news_trend_basket"] * sm["zmom_6"]
mx["price_minus_trend_news"] = z40 - rz(nd["news_trend_basket"], 480, 60)
mx["price_minus_phys"] = z40 - rz(nd["ncw_phys_h12"], 480, 60)
mx["price_minus_macr"] = z40 - rz(nd["ncw_macr_h12"], 480, 60)
mx["price_minus_inv"] = z40 - rz(nd["ncw_inve_h12"], 480, 60)
mx["geo_x_z40_exhaust"] = nd["ncw_geop_h12"] * z40
mx["prd_ac_x_z40_fade"] = nd["cw_prd_ac_h24"] * z40
mx["trend_news_x_hurst"] = nd["news_trend_basket"] * (es["hurst_vr_240"] - 0.5).clip(-0.3, 0.3)
mx["news_net_x_kf_slope"] = nd["hwk_surnet_h8"] * ss["kf_slope_mid"]
mx["open_x_macr_pre"] = sm["open_08_z_rvol"] * nd["cw_mac_pre_h6"]
mx["open_x_geo_fade"] = sm["open_08_z_rvol"] * (-nd["cw_geo_pre_h6"])
mx["burst_x_z40_mr"] = nd["hwk_burst"] * (-z40)
mx["burst_x_mom6"] = nd["hwk_burst"] * sm["zmom_6"]
for c in mx.columns:
    reg(c, "MIXED_NEWS_PRICE", True, f"Live-safe mixed News×Price interaction ({c}).")
FAM["MIXED_NEWS_PRICE"] = mx.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# ==============================================================================
# 10. NYANP MULTI-METRIC, MULTI-HORIZON, SHAPE & CROSS-SPACE KNN (STRICTLY CAUSAL!)
# ==============================================================================
TMP = pd.concat([FAM[k] for k in ("SHORT_MOM", "LONG_MR", "VOL_GEOM_LIVE", "FRACDIFF", "STATE_SPACE", "ENTROPY_SPECTRAL", "SESSION_TUG", "NEWS_CAT_WINDOW")], axis=1)

# 12-bar normalized return trajectory shape vector
shape_mat = np.zeros((N, 12), dtype=float)
rb_arr = r1.fillna(0.0).to_numpy(float)
for lag in range(12):
    if lag == 0: shape_mat[:, 11] = rb_arr
    else: shape_mat[lag:, 11 - lag] = rb_arr[:-lag]
shape_norm = np.clip(shape_mat / np.maximum(shape_mat.std(axis=1, keepdims=True), 1e-6), -4.0, 4.0)

SPACES = {
    "pv": ["z_sma_40d", "z_sma_20d", "ols_slope_60d", "vr_60_240", "zmom_6", "zmom_3", "eff_12", "rvol_240"],
    "np": ["news_trend_basket", "ncw_geop_h12", "cw_prd_ac_h24", "ncw_inve_h12", "z_sma_40d", "zmom_6", "vr_60_240", "rvol_240"],
    "vol": ["rvol_60", "rvol_240", "vr_60_240", "bb_bw_60d", "kurt_240", "vol_of_vol_120"],
    "news": ["ncw_phys_h12", "ncw_macr_h12", "ncw_trad_h12", "ncw_inve_h12", "ncw_geop_h12", "ncw_prod_h12", "ncw_ener_h12", "ncw_supp_h12", "ncw_anal_h12"],
    "state": ["fd_z240_d35", "kf_slope_mid", "kf_resid_slow", "hurst_vr_240", "perm_ent_r_w240", "tug_diff_20d", "cusum_net_k025", "news_trend_basket"],
}

def knn_query(Xtr, Xq, tr_idx, q_idx, y_dict, metric, ks=(40, 80, 160), rbf_bw=None, min_gap=60):
    out = {}
    kmax = max(ks)
    for c0 in range(0, len(q_idx), 512):
        c1 = min(len(q_idx), c0 + 512)
        D = cdist(Xq[c0:c1], Xtr, metric=metric)
        D[np.abs(q_idx[c0:c1, None] - tr_idx[None, :]) < min_gap] = np.inf
        part = np.argpartition(D, kmax, axis=1)[:, :kmax]
        ri = np.arange(c1 - c0)[:, None]
        ds = D[ri, part]; osub = np.argsort(ds, axis=1)
        nbrs = part[ri, osub]; dsort = ds[ri, osub]
        if rbf_bw is not None:
            Km = np.exp(-0.5 * (D / rbf_bw) ** 2)
            ws = np.maximum(Km.sum(axis=1), 1e-12)
            out.setdefault("rbf", np.zeros(len(q_idx)))[c0:c1] = (Km @ y_dict["y12"][tr_idx]) / ws
        for k in ks:
            dk = dsort[:, :k]
            w = 1.0 / (dk + (0.05 if metric == "cosine" else 0.25))
            w /= w.sum(axis=1, keepdims=True)
            for yn, ya in y_dict.items():
                yk = ya[tr_idx[nbrs[:, :k]]]
                out.setdefault(f"{yn}_mean_k{k}", np.zeros(len(q_idx)))[c0:c1] = (w * yk).sum(axis=1)
                if yn == "y12":
                    out.setdefault(f"med_k{k}", np.zeros(len(q_idx)))[c0:c1] = np.median(yk, axis=1)
                    out.setdefault(f"std_k{k}", np.zeros(len(q_idx)))[c0:c1] = yk.std(axis=1)
                    out.setdefault(f"hit_k{k}", np.zeros(len(q_idx)))[c0:c1] = (yk > 0).mean(axis=1) - 0.5
                    out.setdefault(f"dist_k{k}", np.zeros(len(q_idx)))[c0:c1] = dk.mean(axis=1)
                    out.setdefault(f"rv_k{k}", np.zeros(len(q_idx)))[c0:c1] = (w * np.abs(yk)).sum(axis=1)
                    if k == 160:
                        out.setdefault("q10_k160", np.zeros(len(q_idx)))[c0:c1] = np.quantile(yk, 0.10, axis=1)
                        ym = yk.mean(axis=1, keepdims=True); ys_ = np.maximum(yk.std(axis=1, keepdims=True), 1e-6)
                        out.setdefault("skew_k160", np.zeros(len(q_idx)))[c0:c1] = (((yk - ym) / ys_) ** 3).mean(axis=1)
    return out

kc: dict[str, np.ndarray] = {}
def _put(name, b0, b1, arr):
    if name not in kc: kc[name] = np.zeros(N, dtype=float)
    kc[name][b0:b1] = arr

# Purge by max horizon 48h! Every query block >= 2160 sees ONLY neighbors j <= b0 - 48 and |j-t| >= 60.
y_all_dict = {k: targets[k] for k in ("y3", "y6", "y12", "y24", "y48")}
for b0, b1 in zip(block_edges[:-1], block_edges[1:]):
    tr = np.arange(720, b0 - 48)
    tr = tr[np.isfinite(targets["y48"][tr]) & np.isfinite(y12[tr])]
    q = np.arange(b0, b1)

    for sp_nm, scols in SPACES.items():
        M = TMP[scols].to_numpy(float)
        sc = StandardScaler().fit(M[tr])
        Xtr = np.clip(sc.transform(M[tr]), -5, 5)
        Xq = np.clip(sc.transform(M[q]), -5, 5)
        if sp_nm == "pv":
            r_eu = knn_query(Xtr, Xq, tr, q, y_all_dict, "euclidean", (40, 80, 160), rbf_bw=2.2)
            for k in (40, 80, 160):
                for st_ in ("mean", "med", "std", "hit", "dist", "rv"):
                    key_ = f"y12_mean_k{k}" if st_ == "mean" else f"{st_}_k{k}"
                    _put(f"knn_pv_{st_}_k{k}", b0, b1, r_eu[key_])
            for yn in ("y3", "y6", "y24", "y48"):
                _put(f"knn_pv_{yn}_k160", b0, b1, r_eu[f"{yn}_mean_k160"])
            _put("knn_pv_rbf", b0, b1, r_eu["rbf"])
            _put("knn_pv_q10_k160", b0, b1, r_eu["q10_k160"])
            _put("knn_pv_skew_k160", b0, b1, r_eu["skew_k160"])
        elif sp_nm == "np":
            r_eu = knn_query(Xtr, Xq, tr, q, {"y12": y12, "y6": targets["y6"], "y24": targets["y24"]}, "euclidean", (80, 160))
            for k in (80, 160):
                for st_ in ("mean", "med", "std", "hit", "dist", "rv"):
                    key_ = f"y12_mean_k{k}" if st_ == "mean" else f"{st_}_k{k}"
                    _put(f"knn_np_{st_}_k{k}", b0, b1, r_eu[key_])
            _put("knn_np_y6_k160", b0, b1, r_eu["y6_mean_k160"])
            _put("knn_np_y24_k160", b0, b1, r_eu["y24_mean_k160"])
        elif sp_nm == "vol":
            r_eu = knn_query(Xtr, Xq, tr, q, {"y12": y12}, "euclidean", (80,))
            _put("knn_vol_rv_k80", b0, b1, r_eu["rv_k80"])
            _put("knn_vol_dist_k80", b0, b1, r_eu["dist_k80"])
        elif sp_nm == "news":
            r_co = knn_query(Xtr, Xq, tr, q, {"y12": y12}, "cosine", (160,))
            r_l1 = knn_query(Xtr, Xq, tr, q, {"y12": y12}, "cityblock", (160,))
            _put("knn_news_cos_mean_k160", b0, b1, r_co["y12_mean_k160"])
            _put("knn_news_cos_hit_k160", b0, b1, r_co["hit_k160"])
            _put("knn_news_l1_mean_k160", b0, b1, r_l1["y12_mean_k160"])
        elif sp_nm == "state":
            r_co = knn_query(Xtr, Xq, tr, q, {"y12": y12, "y24": targets["y24"]}, "cosine", (80, 160))
            r_l1 = knn_query(Xtr, Xq, tr, q, {"y12": y12}, "cityblock", (160,))
            pca = PCA(whiten=True, random_state=42).fit(Xtr)
            r_mh = knn_query(np.clip(pca.transform(Xtr), -5, 5), np.clip(pca.transform(Xq), -5, 5), tr, q, {"y12": y12}, "euclidean", (160,), rbf_bw=2.5)
            _put("knn_st_cos_mean_k80", b0, b1, r_co["y12_mean_k80"])
            _put("knn_st_cos_mean_k160", b0, b1, r_co["y12_mean_k160"])
            _put("knn_st_cos_hit_k160", b0, b1, r_co["hit_k160"])
            _put("knn_st_cos_y24_k160", b0, b1, r_co["y24_mean_k160"])
            _put("knn_st_l1_mean_k160", b0, b1, r_l1["y12_mean_k160"])
            _put("knn_st_l1_med_k160", b0, b1, r_l1["med_k160"])
            _put("knn_st_maha_mean_k160", b0, b1, r_mh["y12_mean_k160"])
            _put("knn_st_maha_rbf", b0, b1, r_mh["rbf"])
            _put("knn_st_maha_std_k160", b0, b1, r_mh["std_k160"])

    # 12-bar normalized return trajectory SHAPE KNN
    rsh_c = knn_query(shape_norm[tr], shape_norm[q], tr, q, {"y12": y12, "y6": targets["y6"]}, "cosine", (160,))
    rsh_e = knn_query(shape_norm[tr], shape_norm[q], tr, q, {"y12": y12}, "euclidean", (160,))
    _put("knn_shape12_cos_y12_k160", b0, b1, rsh_c["y12_mean_k160"])
    _put("knn_shape12_cos_y6_k160", b0, b1, rsh_c["y6_mean_k160"])
    _put("knn_shape12_cos_hit_k160", b0, b1, rsh_c["hit_k160"])
    _put("knn_shape12_l2_y12_k160", b0, b1, rsh_e["y12_mean_k160"])
    print(f"  KNN block [{b0:5d}, {b1:5d}) <- train_n={len(tr)}", flush=True)

knn_df = pd.DataFrame(kc, index=idx)
# Cross-space nyanp Sharpe & volatility-normalized combinations!
knn_df["knn_pv_sr_k160"] = knn_df["knn_pv_mean_k160"] / (knn_df["knn_pv_std_k160"] + 10.0)
knn_df["knn_np_sr_k160"] = knn_df["knn_np_mean_k160"] / (knn_df["knn_np_std_k160"] + 10.0)
knn_df["knn_st_maha_sr_k160"] = knn_df["knn_st_maha_mean_k160"] / (knn_df["knn_st_maha_std_k160"] + 10.0)
knn_df["knn_pv_over_vol_rv80"] = knn_df["knn_pv_mean_k80"] / (knn_df["knn_vol_rv_k80"] + 10.0)
knn_df["knn_np_over_vol_rv80"] = knn_df["knn_np_mean_k80"] / (knn_df["knn_vol_rv_k80"] + 10.0)
knn_df["knn_blend_pv_np_160"] = 0.5 * knn_df["knn_pv_mean_k160"] + 0.5 * knn_df["knn_np_mean_k160"]
knn_df["knn_blend_all3_160"] = 0.4 * knn_df["knn_pv_mean_k160"] + 0.35 * knn_df["knn_np_mean_k160"] + 0.25 * knn_df["knn_st_cos_mean_k160"]
for c in knn_df.columns:
    reg(c, "NYANP_KNN", True, f"Strictly causal purged nyanp KNN feature (min_gap=60, purge=48h, live-safe mid+vol+news): {c}.")
FAM["NYANP_KNN"] = knn_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# Merge & Save cleanly for ALL agents
F_ALL = pd.concat([FAM[k] for k in FAM], axis=1)
assert not F_ALL.columns.duplicated().any(), f"Duplicate columns: {F_ALL.columns[F_ALL.columns.duplicated()]}"

F_ALL.to_pickle(OUT / "chall3_features.pkl")
np.savez(OUT / "chall3_targets.npz", seal=SEAL, starts=np.array(starts, dtype=int), **targets)
catalog = dict(
    dataset="muniquant_qualifier_history 3",
    n_bars=N,
    n_features=int(F_ALL.shape[1]),
    n_live_safe=int(sum(v["live_safe"] for v in META.values())),
    seal_start_idx=SEAL,
    seal_start_ts=str(idx[SEAL]),
    starts=starts,
    families={k: list(v.columns) for k, v in FAM.items()},
    features=META,
)
(OUT / "feature_catalog.json").write_text(json.dumps(catalog, indent=2))

print(f"\nSAVED CHALL3 MASTER FEATURES: shape={F_ALL.shape} (live_safe={catalog['n_live_safe']}/{catalog['n_features']}) in {time.time() - t0:.1f}s")
for k, v in FAM.items():
    ls = sum(META[c]["live_safe"] for c in v.columns)
    print(f"  {k:20s}: {v.shape[1]:3d} cols (live_safe={ls:3d})")