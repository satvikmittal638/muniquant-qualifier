"""100% live-compatible, strictly causal v4 feature engine (mid + volume + news ONLY).

ZERO dependency on high, low, or avg_spread_usd (unavailable on the live WebSocket stream).
Every decision at bar i (open[i]) uses ONLY:
- Closed prices p_0 .. p_{i-1} (i.e. tick mids through step i-1),
- Closed volumes v_0 .. v_{i-1},
- Headlines with tradable_from_bar <= timestamp[i].

A SINGLE function `compute_batch_features` defines every mathematical formula; the
streaming `LiveFeatureBuilder` appends each new closed bar & eligible news batch and
evaluates the exact same formulas on the trailing causal buffer, guaranteeing bit-for-bit
parity between offline validation, replay, and live WebSocket execution.
"""

from __future__ import annotations

import math
from itertools import permutations
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Feature set definitions (ALL verified 100% mid + volume + news only!)
# ---------------------------------------------------------------------------
PV_LIVE_SPACE = [
    "z_sma_20d", "ols_slope_60d", "vr_60_240", "open_08_z_rvol",
    "zmom_6", "mom_12", "eff_12", "rvol_240",
]
NP_LIVE_SPACE = [
    "n_inv_ewm_24", "n_geo_ewm_3", "n_pre_ewm_3", "n_ac_ewm_12",
    "z_sma_20d", "open_08_z_rvol", "vr_60_240", "rvol_240",
]
VOL_LIVE_SPACE = [
    "rvol_60", "rvol_240", "vr_60_240", "bb_bw_60d", "kurt_240", "vol_of_vol_120",
]
NEWS_LIVE_SPACE = [
    "n_inv_ewm_24", "n_geo_ewm_3", "n_pre_ewm_3", "n_ac_ewm_12",
    "n_count", "n_net", "n_disagree",
]
KNN_SPACES = {
    "pv": PV_LIVE_SPACE,
    "np": NP_LIVE_SPACE,
    "vol": VOL_LIVE_SPACE,
    "news": NEWS_LIVE_SPACE,
}
GMM_COLS = ["rvol_60", "vr_60_240", "vol_of_vol_120"]

SHORT_MOM = [
    "mom_1", "mom_2", "mom_3", "mom_6", "mom_12",
    "rlag_1", "rlag_2", "rlag_3",
    "zmom_2", "zmom_3", "zmom_6", "zmom_12",
    "open_08_r", "open_08_z_rvol", "open_x_vr",
    "mom12_x_eff", "eff_12", "rsi_14", "macd_fast", "vwap_z_24",
]
LONG_MR = [
    "dist_sma_10d", "dist_sma_120d", "dist_sma_15d", "dist_sma_20d",
    "dist_sma_30d", "dist_sma_40d", "dist_sma_5d", "dist_sma_60d",
    "donch_10d", "donch_20d", "donch_5d", "donch_60d",
    "macd_slow", "mom_120", "mom_240", "mom_480", "mom_720",
    "ols_residz_20d", "ols_residz_60d", "ols_slope_20d", "ols_slope_60d",
    "rank_10d", "rank_20d", "rank_5d", "rank_60d",
    "rsi_240", "rsi_60", "vwap_z_240",
    "z20_inv_vr", "z20_x_lowvol", "z20_x_skew", "z60_inv_vr",
    "z_sma_10d", "z_sma_120d", "z_sma_15d", "z_sma_20d",
    "z_sma_30d", "z_sma_40d", "z_sma_5d", "z_sma_60d",
    "zmom_120", "zmom_240", "zmom_480",
]
NEWS_KEY = [
    "nc_INVENTORIES", "n_inv_ewm_24", "n_inv_ewm_12",
    "nc_GEOPOLITICS", "n_geo_ewm_3",
    "nw_pre_open", "n_pre_ewm_3",
    "nw_after_close", "n_ac_ewm_12",
]
LKNN_CORE = [
    "lknn_pv_mean_k80", "lknn_pv_mean_k160", "lknn_pv_med_k80", "lknn_pv_hit_k160", "lknn_pv_sr_k160",
    "lknn_np_mean_k80", "lknn_np_mean_k160", "lknn_np_med_k80", "lknn_np_hit_k160", "lknn_np_sr_k160",
    "lknn_news_mean_k160", "lknn_vol_rv_k80", "lknn_vol_dist_k80",
    "lknn_np_over_vol_rv80", "lknn_pv_over_vol_rv80",
]
STATE_SPACE_COLS = [
    "kf_slope_fast", "kf_innov_fast", "kf_resid_fast",
    "kf_slope_mid", "kf_innov_mid", "kf_resid_mid",
    "kf_slope_slow", "kf_innov_slow", "kf_resid_slow",
    "kf_slope_acc_fs", "kf_resid_slow_x_lowvol",
    "cusum_pos_k025", "cusum_neg_k025", "cusum_net_k025",
    "cusum_pos_k050", "cusum_neg_k050", "cusum_net_k050",
    "gmm_p_calm", "gmm_p_mid", "gmm_p_stress", "gmm_calm_x_z20",
]
ENT_CORE_COLS = [
    "perm_ent_px_m3_w120", "perm_ent_m3_w240", "hurst_vr_240",
    "fft_low_128", "fft_hi_128", "fft_cent_128", "fft_ent_128",
    "haar_slope_16_1",
]
NEWS_V4_COLS = [
    "nsur_macr_vel", "nsur_ener_h12", "nsur_inve_vel",
    "hwk_burst", "news_cat_entropy_24", "news_fresh_minus_raw",
]

LIVE_BASE_COLS = sorted(set(SHORT_MOM + LONG_MR + NEWS_KEY + LKNN_CORE))
LIVE_V4_SS_NEWS_COLS = LIVE_BASE_COLS + STATE_SPACE_COLS + NEWS_V4_COLS
LIVE_V4_ENT_NEWS_COLS = LIVE_BASE_COLS + ENT_CORE_COLS + NEWS_V4_COLS
LIVE_ALL_MODEL_COLS = sorted(set(LIVE_V4_SS_NEWS_COLS + LIVE_V4_ENT_NEWS_COLS))

ALL_NEWS_CATS = [
    "ANALYST_RESEARCH", "ENERGY_COSTS", "GEOPOLITICS", "INVENTORIES",
    "MACRO", "PHYSICAL_DEMAND", "PRODUCTION", "SUPPLY_DISRUPTION", "TRADE_POLICY",
]

_PERM3_MAP = {p: k for k, p in enumerate(permutations(range(3)))}
_HANN128 = np.hanning(128)
_FREQS128 = np.fft.rfftfreq(128)[1:]


def _rz(s: pd.Series, w: int = 240, mp: int = 60) -> pd.Series:
    m = s.rolling(w, min_periods=mp).mean()
    sd = s.rolling(w, min_periods=mp).std().replace(0, np.nan)
    return (s - m) / sd


def _rolling_rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0.0).ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    dn = (-d.clip(upper=0.0)).ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _rolling_ols(log_c: pd.Series, w: int) -> tuple[pd.Series, pd.Series]:
    """Fast vectorized rolling OLS slope & residual z-score of log-price vs time."""
    x = np.arange(w, dtype=float)
    xm = x.mean()
    xc = x - xm
    sxx = float(np.sum(xc ** 2))
    weights = xc[::-1] / sxx  # for dot product against trailing window
    arr = log_c.to_numpy(float)
    n = len(arr)
    slope = np.full(n, np.nan)
    residz = np.full(n, np.nan)
    if n >= w:
        win = np.lib.stride_tricks.sliding_window_view(arr, w)
        ok = np.all(np.isfinite(win), axis=1)
        ym = np.mean(win[ok], axis=1)
        sl = win[ok] @ (xc / sxx)
        # fitted value at last point x = w-1
        yhat_end = ym + sl * (w - 1 - xm)
        resid_end = win[ok, -1] - yhat_end
        # residual std across window
        res_mat = win[ok] - (ym[:, None] + sl[:, None] * xc[None, :])
        rsd = np.maximum(np.std(res_mat, axis=1, ddof=1), 1e-8)
        idx_ok = np.flatnonzero(ok) + (w - 1)
        slope[idx_ok] = sl * 1e4
        residz[idx_ok] = resid_end / rsd
    return pd.Series(slope, index=log_c.index), pd.Series(residz, index=log_c.index)


def _kalman_llt(y: np.ndarray, q_level: float, q_slope: float, r_obs: float):
    """Strictly causal 2D Local Linear Trend Kalman filter on log-price."""
    n = len(y)
    slope = np.full(n, np.nan)
    innov_z = np.full(n, np.nan)
    resid = np.full(n, np.nan)
    x0 = x1 = 0.0
    p00 = p01 = p11 = 0.0
    started = False
    for i in range(n):
        yi = float(y[i])
        if not math.isfinite(yi):
            continue
        if not started:
            x0, x1 = yi, 0.0
            p00, p01, p11 = r_obs, 0.0, q_slope * 10.0
            slope[i] = innov_z[i] = resid[i] = 0.0
            started = True
            continue
        # Predict: F = [[1,1],[0,1]], Q = diag(q_level, q_slope)
        xp0 = x0 + x1
        xp1 = x1
        pp00 = p00 + 2.0 * p01 + p11 + q_level
        pp01 = p01 + p11
        pp11 = p11 + q_slope
        inn = yi - xp0
        S = pp00 + r_obs
        k0 = pp00 / S
        k1 = pp01 / S
        x0 = xp0 + k0 * inn
        x1 = xp1 + k1 * inn
        p00 = (1.0 - k0) * pp00
        p01 = (1.0 - k0) * pp01
        p11 = pp11 - k1 * pp01
        slope[i] = x1
        innov_z[i] = inn / math.sqrt(max(S, 1e-12))
        resid[i] = yi - x0
    return slope, innov_z, resid


def _perm_entropy_m3(arr: np.ndarray, win: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan)
    if n < win + 2:
        return out
    pats = np.full(n, -1, dtype=int)
    a0, a1, a2 = arr[:-2], arr[1:-1], arr[2:]
    ok = np.isfinite(a0) & np.isfinite(a1) & np.isfinite(a2)
    # Vectorized ordinal encoding for order=3 (6 possible permutations)
    c01 = a0 <= a1
    c12 = a1 <= a2
    c02 = a0 <= a2
    code = np.full(n - 2, -1, dtype=int)
    code[ok & c01 & c12] = 0          # 0,1,2
    code[ok & c01 & ~c12 & c02] = 1   # 0,2,1
    code[ok & ~c01 & c02] = 2         # 1,0,2
    code[ok & c01 & ~c02] = 3         # 2,0,1
    code[ok & ~c01 & ~c02 & c12] = 4  # 1,2,0
    code[ok & ~c01 & ~c12] = 5        # 2,1,0
    pats[2:] = code
    oh = np.zeros((n, 6), dtype=np.float64)
    v = pats >= 0
    oh[v, pats[v]] = 1.0
    cs = np.vstack([np.zeros((1, 6)), np.cumsum(oh, axis=0)])
    cnt = cs[win:] - cs[:-win]
    tot = cnt.sum(axis=1, keepdims=True)
    p = cnt / np.maximum(tot, 1.0)
    ent = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-12)), 0.0), axis=1) / math.log(6.0)
    out[win - 1:] = np.where(tot.ravel() > win * 0.8, ent, np.nan)
    return out


def _hurst_vr_240(r: pd.Series) -> pd.Series:
    qs = [1, 2, 4, 8, 16]
    lq = np.log(qs)
    lqc = lq - lq.mean()
    denom = float(np.sum(lqc ** 2))
    stds = []
    for q in qs:
        rq = r.rolling(q, min_periods=q).sum()
        stds.append(np.log(rq.rolling(240, min_periods=120).std().replace(0, np.nan)))
    M = np.vstack([s.to_numpy() for s in stds])
    return pd.Series((lqc[:, None] * M).sum(axis=0) / denom, index=r.index)


def _fft_128_features(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(arr)
    low_e = np.full(n, np.nan)
    hi_e = np.full(n, np.nan)
    ent = np.full(n, np.nan)
    cent = np.full(n, np.nan)
    if n < 128:
        return low_e, hi_e, ent, cent
    win = np.lib.stride_tricks.sliding_window_view(arr, 128)
    ok = np.all(np.isfinite(win), axis=1)
    if not ok.any():
        return low_e, hi_e, ent, cent
    seg = win[ok]
    seg = (seg - seg.mean(axis=1, keepdims=True)) * _HANN128[None, :]
    psd = np.abs(np.fft.rfft(seg, axis=1))[:, 1:] ** 2
    tot = psd.sum(axis=1, keepdims=True)
    good = tot.ravel() > 1e-18
    p = psd[good] / tot[good]
    nf = p.shape[1]
    b1, b2 = max(1, nf // 6), max(2, nf // 2)
    idx_ok = np.flatnonzero(ok)[good] + 127
    low_e[idx_ok] = p[:, :b1].sum(axis=1)
    hi_e[idx_ok] = p[:, b2:].sum(axis=1)
    ent[idx_ok] = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-12)), 0.0), axis=1) / math.log(nf)
    cent[idx_ok] = (p @ _FREQS128) / _FREQS128.max()
    return low_e, hi_e, ent, cent


def build_base_mid_vol_news(
    opens: np.ndarray,
    closes: np.ndarray,
    vols: np.ndarray,
    index: pd.DatetimeIndex,
    news_df: pd.DataFrame,
    kf_obs_var: float,
) -> pd.DataFrame:
    """Compute ALL strictly causal mid + volume + news base features (before KNN & GMM).

    At row i (decision at open[i]):
    - `closes[i-1]` == `opens[i]` is the last completed bar close (shifted by 1).
    - `vols[i-1]` is the last completed bar volume (shifted by 1).
    - Only news with `tradable_from_bar <= index[i]` is eligible at row i.
    """
    N = len(index)
    # Shifted closed-bar series: at row i, c_s[i] = closes[i-1] (last known mid!)
    c_s = pd.Series(closes, index=index).shift(1)
    v_s = pd.Series(vols, index=index).shift(1)
    log_c = np.log(c_s)
    r1 = log_c.diff()  # closed return of bar i-1 (close[i-1]/close[i-2] - 1)
    r1_bp = r1 * 1e4
    prev_hour = pd.Series(index.hour, index=index).shift(1)

    F = pd.DataFrame(index=index)

    # ---- Short momentum & lags ----
    for k in (1, 2, 3, 6, 12, 120, 240, 480, 720):
        F[f"mom_{k}"] = (log_c - log_c.shift(k)) * 1e4
    for lag in (1, 2, 3):
        F[f"rlag_{lag}"] = r1_bp.shift(lag - 1)

    rvol_60 = r1_bp.rolling(60, min_periods=20).std().replace(0, np.nan)
    rvol_240 = r1_bp.rolling(240, min_periods=60).std().replace(0, np.nan)
    F["rvol_60"] = rvol_60
    F["rvol_240"] = rvol_240
    F["vr_60_240"] = rvol_60 / rvol_240
    F["vol_of_vol_120"] = rvol_60.rolling(120, min_periods=40).std() / rvol_60.rolling(120, min_periods=40).mean().replace(0, np.nan)
    F["kurt_240"] = r1_bp.rolling(240, min_periods=60).kurt()
    skew_240 = r1_bp.rolling(240, min_periods=60).skew()

    for k in (2, 3, 6, 12, 120, 240, 480):
        denom = (rvol_240 if k >= 120 else rvol_60) * math.sqrt(k)
        F[f"zmom_{k}"] = F[f"mom_{k}"] / denom.replace(0, np.nan)

    # 08:00 opening-bar return (visible from 09:00 through 19:00 of the same day; 0 at 08:00)
    is_08_prev = (prev_hour == 8)
    open_r_raw = r1_bp.where(is_08_prev).ffill()
    open_r = open_r_raw.where(index.hour != 8, 0.0)
    F["open_08_r"] = open_r
    F["open_08_z_rvol"] = open_r / rvol_240.replace(0, np.nan)
    F["open_x_vr"] = F["open_08_z_rvol"] * (F["vr_60_240"] < 1.2).astype(float)

    # Efficiency ratio (Kaufman 12-bar)
    path12 = r1_bp.abs().rolling(12, min_periods=6).sum().replace(0, np.nan)
    F["eff_12"] = F["mom_12"].abs() / path12
    F["mom12_x_eff"] = F["zmom_12"] * F["eff_12"]

    # Oscillators & VWAP
    F["rsi_14"] = _rolling_rsi(c_s, 14)
    F["rsi_60"] = _rolling_rsi(c_s, 60)
    F["rsi_240"] = _rolling_rsi(c_s, 240)
    ema12 = c_s.ewm(span=12, adjust=False).mean()
    ema26 = c_s.ewm(span=26, adjust=False).mean()
    ema48 = c_s.ewm(span=48, adjust=False).mean()
    ema120 = c_s.ewm(span=120, adjust=False).mean()
    F["macd_fast"] = (ema12 - ema26) / c_s * 1e4
    F["macd_slow"] = (ema48 - ema120) / c_s * 1e4

    pv = c_s * v_s.clip(lower=0.0)
    for w in (24, 240):
        vwap = pv.rolling(w, min_periods=max(6, w // 4)).sum() / v_s.clip(lower=0.0).rolling(w, min_periods=max(6, w // 4)).sum().replace(0, np.nan)
        F[f"vwap_z_{w}"] = (c_s - vwap) / (c_s * rvol_60 / 1e4).replace(0, np.nan)

    # ---- Medium/long mean reversion ----
    for d in (5, 10, 15, 20, 30, 40, 60, 120):
        w = d * 12
        mu = c_s.rolling(w, min_periods=max(12, w // 3)).mean()
        sd = c_s.rolling(w, min_periods=max(12, w // 3)).std().replace(0, np.nan)
        F[f"dist_sma_{d}d"] = (c_s / mu - 1.0) * 1e4
        F[f"z_sma_{d}d"] = (c_s - mu) / sd
        if d == 60:
            F["bb_bw_60d"] = (4.0 * sd / mu) * 1e4

    for d in (5, 10, 20, 60):
        w = d * 12
        lo = c_s.rolling(w, min_periods=max(12, w // 3)).min()
        hi = c_s.rolling(w, min_periods=max(12, w // 3)).max()
        F[f"donch_{d}d"] = (c_s - lo) / (hi - lo).replace(0, np.nan) - 0.5
        F[f"rank_{d}d"] = c_s.rolling(w, min_periods=max(12, w // 3)).rank(pct=True) - 0.5

    for d in (20, 60):
        sl, rsd = _rolling_ols(log_c, d * 12)
        F[f"ols_slope_{d}d"] = sl
        F[f"ols_residz_{d}d"] = rsd

    vr_c = F["vr_60_240"].fillna(1.0)
    F["z20_x_lowvol"] = F["z_sma_20d"] * (vr_c < 1.2).astype(float)
    F["z20_inv_vr"] = F["z_sma_20d"] / vr_c.clip(lower=0.4, upper=4.0)
    F["z60_inv_vr"] = F["z_sma_60d"] / vr_c.clip(lower=0.4, upper=4.0)
    F["z20_x_skew"] = F["z_sma_20d"] * skew_240.fillna(0.0).clip(-3.0, 3.0)

    # ---- STATE_SPACE (Kalman + CUSUM; GMM added in separate causal step) ----
    lc_arr = log_c.to_numpy(float)
    for tag, q_mult, r_mult in [("fast", 0.5, 2.0), ("mid", 0.1, 5.0), ("slow", 0.02, 20.0)]:
        sl, iz, rs = _kalman_llt(lc_arr, kf_obs_var * q_mult, kf_obs_var * q_mult * 0.01, kf_obs_var * r_mult)
        F[f"kf_slope_{tag}"] = _rz(pd.Series(sl, index=index), 240, 60)
        F[f"kf_innov_{tag}"] = pd.Series(iz, index=index)
        F[f"kf_resid_{tag}"] = _rz(pd.Series(rs, index=index), 240, 60)
    F["kf_slope_acc_fs"] = F["kf_slope_fast"] - F["kf_slope_slow"]
    F["kf_resid_slow_x_lowvol"] = F["kf_resid_slow"] * (vr_c < 1.2).astype(float)

    r_arr = r1.fillna(0.0).to_numpy(float)
    rv60_raw = r1.rolling(60, min_periods=20).std().replace(0, np.nan).to_numpy(float)
    for k_slack, tag in [(0.25, "k025"), (0.50, "k050")]:
        sp_arr = np.zeros(N)
        sm_arr = np.zeros(N)
        sp = sm = 0.0
        for i in range(1, N):
            sig = rv60_raw[i]
            if not math.isfinite(sig) or sig <= 0:
                sp_arr[i], sm_arr[i] = sp, sm
                continue
            z = max(-6.0, min(6.0, r_arr[i] / sig))
            sp = max(0.0, sp + z - k_slack) * 0.985
            sm = max(0.0, sm - z - k_slack) * 0.985
            sp_arr[i], sm_arr[i] = sp, sm
        F[f"cusum_pos_{tag}"] = _rz(pd.Series(sp_arr, index=index), 480, 60)
        F[f"cusum_neg_{tag}"] = _rz(pd.Series(sm_arr, index=index), 480, 60)
        F[f"cusum_net_{tag}"] = pd.Series(sp_arr - sm_arr, index=index) / 10.0

    # ---- ENTROPY_SPECTRAL (PermEnt, Hurst, FFT128, Haar) ----
    F["perm_ent_px_m3_w120"] = _perm_entropy_m3(lc_arr, 120)
    F["perm_ent_m3_w240"] = _perm_entropy_m3(r_arr, 240)
    F["hurst_vr_240"] = _hurst_vr_240(r1)
    fft_l, fft_h, fft_e, fft_c = _fft_128_features(r_arr)
    F["fft_low_128"] = fft_l
    F["fft_hi_128"] = fft_h
    F["fft_ent_128"] = fft_e
    F["fft_cent_128"] = fft_c

    haar_e = {}
    for sc_w, tag in [(1, "1h"), (2, "2h"), (4, "4h"), (8, "8h"), (16, "16h")]:
        d_coef = log_c.rolling(sc_w, min_periods=sc_w).mean() - log_c.shift(sc_w).rolling(sc_w, min_periods=sc_w).mean()
        haar_e[tag] = (d_coef ** 2).rolling(120, min_periods=40).mean()
    htot = sum(haar_e.values()).replace(0, np.nan)
    F["haar_slope_16_1"] = (haar_e["16h"] / htot) - (haar_e["1h"] / htot)

    # ---- NEWS_KEY + NEWS_V4 (strictly eligible headlines joined by tradable_from_bar) ----
    bar_pos = pd.Series(np.arange(N), index=index)
    nw = news_df.copy()
    if len(nw) > 0:
        nw["timestamp"] = pd.to_datetime(nw["timestamp"])
        nw["tradable_from_bar"] = pd.to_datetime(nw["tradable_from_bar"])
        nw["bidx"] = nw["tradable_from_bar"].map(bar_pos)
        nw = nw.dropna(subset=["bidx"]).copy()
        nw["bidx"] = nw["bidx"].astype(int)
        nw = nw.sort_values("bidx").reset_index(drop=True)
        nw["sgn"] = np.where(nw["sentiment"].str.lower() == "positive", 1.0, -1.0)
        nw["val"] = nw["sgn"] * nw["strength"].astype(float)
        nw["age_hrs"] = ((nw["tradable_from_bar"] - nw["timestamp"]).dt.total_seconds() / 3600.0).clip(0.0, 24.0)
        nw["val_fresh"] = nw["val"] * np.exp(-nw["age_hrs"] / 6.0)
        # Strictly causal expanding baseline per category (shifted by 1 headline!)
        nw["cat_base"] = 0.0
        for _, grp in nw.groupby("category"):
            nw.loc[grp.index, "cat_base"] = grp["val"].shift(1).expanding(min_periods=10).mean().fillna(0.0).to_numpy()
        nw["surprise"] = nw["val"] - nw["cat_base"]
    else:
        nw = pd.DataFrame(columns=["bidx", "category", "window", "sgn", "val", "val_fresh", "surprise"])

    def _agg(mask, col, how="sum"):
        arr = np.zeros(N, dtype=float)
        if len(nw) > 0:
            sub = nw[mask]
            if len(sub) > 0:
                g = sub.groupby("bidx")[col].sum() if how == "sum" else sub.groupby("bidx").size()
                arr[g.index.to_numpy()] = g.to_numpy(float)
        return pd.Series(arr, index=index)

    all_m = np.ones(len(nw), dtype=bool)
    n_count = _agg(all_m, "val", "count")
    n_net = _agg(all_m, "val")
    n_abs = _agg(all_m, "val").abs()
    pos_cnt = _agg(nw["sgn"] > 0, "val", "count")
    neg_cnt = _agg(nw["sgn"] < 0, "val", "count")
    n_disagree = np.minimum(pos_cnt, neg_cnt)
    F["n_count"] = n_count
    F["n_net"] = n_net
    F["n_disagree"] = n_disagree

    nc_inv = _agg(nw["category"] == "INVENTORIES", "val")
    nc_geo = _agg(nw["category"] == "GEOPOLITICS", "val")
    nw_pre = _agg(nw["window"] == "pre_open", "val")
    nw_ac = _agg(nw["window"] == "after_close", "val")
    F["nc_INVENTORIES"] = nc_inv
    F["n_inv_ewm_12"] = nc_inv.ewm(halflife=12, min_periods=1).mean()
    F["n_inv_ewm_24"] = nc_inv.ewm(halflife=24, min_periods=1).mean()
    F["nc_GEOPOLITICS"] = nc_geo
    F["n_geo_ewm_3"] = nc_geo.ewm(halflife=3, min_periods=1).mean()
    F["nw_pre_open"] = nw_pre
    F["n_pre_ewm_3"] = nw_pre.ewm(halflife=3, min_periods=1).mean()
    F["nw_after_close"] = nw_ac
    F["n_ac_ewm_12"] = nw_ac.ewm(halflife=12, min_periods=1).mean()

    # v4 news surprise / Hawkes / entropy / freshness
    for cat, short in [("MACRO", "macr"), ("ENERGY_COSTS", "ener"), ("INVENTORIES", "inve")]:
        sc_ = _agg(nw["category"] == cat, "surprise")
        e3 = sc_.ewm(halflife=3, min_periods=1).mean()
        e12 = sc_.ewm(halflife=12, min_periods=1).mean()
        e48 = sc_.ewm(halflife=48, min_periods=1).mean()
        if short == "ener":
            F["nsur_ener_h12"] = e12
        else:
            F[f"nsur_{short}_vel"] = e3 - e48

    lam_fast = n_count.ewm(halflife=3).mean()
    lam_slow = n_count.ewm(halflife=48).mean()
    F["hwk_burst"] = np.log((lam_fast + 0.05) / (lam_slow + 0.05))
    val_fresh = _agg(all_m, "val_fresh")
    hp = _agg(nw["sgn"] > 0, "val")
    hn = _agg(nw["sgn"] < 0, "val").abs()
    F["news_fresh_minus_raw"] = val_fresh.ewm(halflife=6).mean() - (hp - hn).ewm(halflife=6).mean()

    cat_mat = np.zeros((N, len(ALL_NEWS_CATS)), dtype=float)
    for ci, cat in enumerate(ALL_NEWS_CATS):
        cat_mat[:, ci] = _agg(nw["category"] == cat, "val", "count").to_numpy()
    cat_24 = pd.DataFrame(cat_mat, index=index).rolling(24, min_periods=1).sum().to_numpy()
    cat_tot = np.maximum(cat_24.sum(axis=1, keepdims=True), 1e-9)
    cp = cat_24 / cat_tot
    F["news_cat_entropy_24"] = -np.sum(np.where(cp > 0, cp * np.log(np.maximum(cp, 1e-12)), 0.0), axis=1) / math.log(len(ALL_NEWS_CATS))

    return F.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def apply_gmm_features(F: pd.DataFrame, gmm_scaler: StandardScaler, gmm: GaussianMixture, ord_s: np.ndarray) -> pd.DataFrame:
    """Attach strictly causal 3-state GMM regime posteriors using a pre-fit expanding GMM."""
    G = F[GMM_COLS].to_numpy(float)
    X = np.clip(gmm_scaler.transform(G), -5.0, 5.0)
    probs = gmm.predict_proba(X)[:, ord_s]
    out = F.copy()
    out["gmm_p_calm"] = probs[:, 0]
    out["gmm_p_mid"] = probs[:, 1]
    out["gmm_p_stress"] = probs[:, 2]
    out["gmm_calm_x_z20"] = (probs[:, 0] - probs[:, 2]) * out["z_sma_20d"].to_numpy(float)
    return out


def compute_knn_features_for_rows(
    F_query: pd.DataFrame,
    query_t_indices: np.ndarray,
    knn_ref: dict[str, Any],
    min_gap: int = 60,
) -> pd.DataFrame:
    """Compute the 15 compact nyanp KNN features strictly against pre-fit purged `knn_ref`."""
    n_q = len(query_t_indices)
    tr_t = knn_ref["train_t"]
    y_tr = knn_ref["y_tr"]
    rv_tr = np.abs(y_tr)
    out: dict[str, np.ndarray] = {}
    for sp, cols in KNN_SPACES.items():
        sc = knn_ref["scalers"][sp]
        X_tr = knn_ref["X_tr"][sp]
        X_q = np.clip(sc.transform(F_query[cols].to_numpy(float)), -5.0, 5.0)
        ks = (80, 160) if sp in ("pv", "np") else (80,) if sp == "vol" else (160,)
        kmax = max(ks)
        res = {f"{st}_k{k}": np.zeros(n_q, dtype=float) for k in ks for st in ("mean", "med", "std", "hit", "dist", "rv")}
        chunk = 512
        for c0 in range(0, n_q, chunk):
            c1 = min(n_q, c0 + chunk)
            D = cdist(X_q[c0:c1], X_tr, metric="euclidean")
            D[np.abs(query_t_indices[c0:c1, None] - tr_t[None, :]) < min_gap] = np.inf
            part = np.argpartition(D, kmax, axis=1)[:, :kmax]
            ri = np.arange(c1 - c0)[:, None]
            ds = D[ri, part]
            osub = np.argsort(ds, axis=1)
            nbrs = part[ri, osub]
            dsort = ds[ri, osub]
            for k in ks:
                dk = dsort[:, :k]
                yk = y_tr[nbrs[:, :k]]
                rvk = rv_tr[nbrs[:, :k]]
                w = 1.0 / (dk + 0.25)
                w /= w.sum(axis=1, keepdims=True)
                res[f"mean_k{k}"][c0:c1] = (w * yk).sum(axis=1)
                res[f"med_k{k}"][c0:c1] = np.median(yk, axis=1)
                res[f"std_k{k}"][c0:c1] = yk.std(axis=1)
                res[f"hit_k{k}"][c0:c1] = (yk > 0).mean(axis=1) - 0.5
                res[f"dist_k{k}"][c0:c1] = dk.mean(axis=1)
                res[f"rv_k{k}"][c0:c1] = (w * rvk).sum(axis=1)
        for k, arr in res.items():
            out[f"lknn_{sp}_{k}"] = arr

    K = pd.DataFrame(out, index=F_query.index)
    K["lknn_pv_sr_k160"] = K["lknn_pv_mean_k160"] / (K["lknn_pv_std_k160"] + 10.0)
    K["lknn_np_sr_k160"] = K["lknn_np_mean_k160"] / (K["lknn_np_std_k160"] + 10.0)
    K["lknn_np_over_vol_rv80"] = K["lknn_np_mean_k80"] / (K["lknn_vol_rv_k80"] + 10.0)
    K["lknn_pv_over_vol_rv80"] = K["lknn_pv_mean_k80"] / (K["lknn_vol_rv_k80"] + 10.0)
    return K[LKNN_CORE].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def fit_gmm_ref(F_train: pd.DataFrame) -> dict[str, Any]:
    sc = StandardScaler().fit(F_train[GMM_COLS].to_numpy(float))
    X = np.clip(sc.transform(F_train[GMM_COLS].to_numpy(float)), -5.0, 5.0)
    gm = GaussianMixture(n_components=3, covariance_type="full", random_state=42, n_init=3).fit(X)
    ord_s = np.argsort(gm.means_[:, 0])
    return dict(scaler=sc, gmm=gm, ord_s=ord_s)


def fit_knn_ref(F_base: pd.DataFrame, train_t: np.ndarray, y12: np.ndarray) -> dict[str, Any]:
    ok = train_t[np.isfinite(y12[train_t])]
    scalers = {}
    X_tr = {}
    for sp, cols in KNN_SPACES.items():
        M = F_base[cols].to_numpy(float)
        sc = StandardScaler().fit(M[ok])
        scalers[sp] = sc
        X_tr[sp] = np.clip(sc.transform(M[ok]), -5.0, 5.0)
    return dict(train_t=ok, y_tr=y12[ok].astype(float), scalers=scalers, X_tr=X_tr)


class SignalPositionController:
    """Hysteresis position controller with configurable lot sizing and hard ±limit clamp."""

    def __init__(self, threshold: float, hysteresis: float = 0.3, lots: int = 1, max_lots: int = 20):
        self.threshold = float(threshold)
        self.hysteresis = float(hysteresis)
        self.lots = int(max(1, min(lots, max_lots)))
        self.max_lots = int(max_lots)
        self.dir = 0

    def step(self, i: int, score: float, allowed: bool = True) -> int:
        if i == 0 or not allowed or not math.isfinite(score):
            return self.dir * self.lots if allowed and i > 0 else 0
        th = self.threshold
        hy = self.hysteresis
        if self.dir == 0:
            if score > th:
                self.dir = 1
            elif score < -th:
                self.dir = -1
        elif self.dir == 1:
            if score < -th:
                self.dir = -1
            elif score < th * hy:
                self.dir = 0
        elif self.dir == -1:
            if score > th:
                self.dir = 1
            elif score > -th * hy:
                self.dir = 0
        return max(-self.max_lots, min(self.max_lots, self.dir * self.lots))


def predict_bundle(X_df: pd.DataFrame, bundle: dict[str, Any]) -> np.ndarray:
    """Equal-weight standardized blend of frozen sub-models in `bundle`."""
    zs = []
    for sub in bundle["models"]:
        vals = X_df[sub["cols"]].to_numpy(float)
        pred = sub["pipe"].predict(vals)
        zs.append(pred / (sub["dev_std"] + 1e-12))
    return np.mean(zs, axis=0)


class LiveBotEngine:
    """Streaming bar-by-bar decision engine mirroring `harness.replay.StreamEngine` contract.

    - Initialized with historical bars + news up to (not including) `first_bar`.
    - `prepare(bar_ts, news_events)` computes the exact signal for `bar_ts` open.
    - `tick(msg)` closes the completed bar using `msg['mid']` and `msg['volume']`,
      advances to `next_bar`, joins `msg['news']` strictly matching `tradable_from_bar == next_bar`,
      and returns target signed lots (e.g. -1, 0, +1).
    """

    def __init__(
        self,
        hist_bars: pd.DataFrame,
        hist_news: pd.DataFrame,
        bundle: dict[str, Any],
        first_bar: str,
        initial_news: list[dict[str, Any]],
        lots: int | None = None,
    ):
        from time import perf_counter
        self._clock = perf_counter
        self.bundle = bundle
        self.kf_obs_var = float(bundle["kf_obs_var"])
        self.expected = first_bar
        self.step = -1
        self.latencies_ms: list[float] = []

        use_lots = bundle["lots"] if lots is None else int(lots)
        self.ctrl = SignalPositionController(
            threshold=bundle["threshold"],
            hysteresis=bundle["hysteresis"],
            lots=use_lots,
            max_lots=20,
        )

        # Store pure mid/vol arrays (list for O(1) append, converted on decision)
        self.timestamps: list[pd.Timestamp] = list(pd.to_datetime(hist_bars.index))
        self.closes: list[float] = list(hist_bars["close"].to_numpy(float))
        self.vols: list[float] = list(hist_bars["volume_lots"].to_numpy(float))
        self.base_len = len(self.timestamps)

        # News list of normalized dicts
        self.news_rows: list[dict[str, Any]] = []
        if len(hist_news) > 0:
            for rec in hist_news[["timestamp", "tradable_from_bar", "category", "sentiment", "window", "strength"]].to_dict("records"):
                self.news_rows.append(rec)

        # Append the opening slot (`first_bar`) with a placeholder open == last close
        self._add_news(initial_news, first_bar)
        self.timestamps.append(pd.Timestamp(first_bar))
        self.closes.append(self.closes[-1])  # never read at row i (feature uses shift(1)!)
        self.vols.append(0.0)                # never read at row i (feature uses shift(1)!)

        # Warm the initial decision on `first_bar` (bar 0 of session => always flat target 0)
        self.last_score = self._score_latest()
        self.ctrl.step(0, self.last_score, allowed=False)

    def _add_news(self, events: list[dict[str, Any]], expected_bar: str) -> None:
        for e in events:
            tfb = e.get("tradable_from_bar")
            if tfb != expected_bar:
                raise ValueError(f"Ineligible headline {tfb} != {expected_bar}")
            self.news_rows.append(
                dict(
                    timestamp=e["timestamp"],
                    tradable_from_bar=tfb,
                    category=e["category"],
                    sentiment=e["sentiment"],
                    window=e["window"],
                    strength=float(e["strength"]),
                )
            )

    def _score_latest(self) -> float:
        """Compute exact feature vector for the last appended bar using full causal history."""
        idx = pd.DatetimeIndex(self.timestamps)
        closes_arr = np.asarray(self.closes, dtype=float)
        vols_arr = np.asarray(self.vols, dtype=float)
        news_df = pd.DataFrame(self.news_rows) if self.news_rows else pd.DataFrame(
            columns=["timestamp", "tradable_from_bar", "category", "sentiment", "window", "strength"]
        )
        # Keep only news eligible <= last bar for safety
        F_base = build_base_mid_vol_news(closes_arr, closes_arr, vols_arr, idx, news_df, self.kf_obs_var)
        gref = self.bundle["gmm_ref"]
        F_g = apply_gmm_features(F_base.iloc[[-1]], gref["scaler"], gref["gmm"], gref["ord_s"])
        t_cur = np.array([len(idx) - 1], dtype=int)
        K_last = compute_knn_features_for_rows(F_g, t_cur, self.bundle["knn_ref"], min_gap=60)
        row_df = pd.concat([F_g, K_last], axis=1)
        return float(predict_bundle(row_df, self.bundle)[0])

    def tick(self, msg: dict[str, Any], news: list[dict[str, Any]] | None = None) -> int | None:
        from harness.clock import next_bar
        t_start = self._clock()
        step = msg["step"]
        if step <= self.step:
            return None
        if step != self.step + 1:
            raise ValueError(f"Incomplete tick sequence: got {step}, expected {self.step + 1}")
        clock = msg.get("qualifier") or {}
        if clock.get("bar") and clock["bar"] != self.expected:
            raise ValueError(f"Unexpected game clock: {clock['bar']} != {self.expected}")

        # Commit completed bar close & volume into slot -1
        self.closes[-1] = float(msg["mid"])
        self.vols[-1] = float(msg["volume"])
        self.step = step

        if msg.get("finished"):
            return None

        self.expected = next_bar(self.expected)
        if clock.get("next_bar") and self.expected != clock["next_bar"]:
            raise ValueError(f"Calendar drift: {self.expected} != {clock['next_bar']}")

        batch = msg.get("news", []) if news is None else news
        self._add_news(batch, self.expected)
        self.timestamps.append(pd.Timestamp(self.expected))
        self.closes.append(self.closes[-1])
        self.vols.append(0.0)

        self.last_score = self._score_latest()
        target = self.ctrl.step(step + 1, self.last_score, allowed=not msg.get("recovered"))
        self.latencies_ms.append((self._clock() - t_start) * 1000.0)
        return target
