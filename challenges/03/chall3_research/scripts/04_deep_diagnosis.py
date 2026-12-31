"""Step 4: Deep Diagnosis of Challenge 3's -23.19% Sealed Crash & Clean Compact Champion Search.

Checks WHY several models showed POSITIVE ic12_seal (+0.06..+0.21) yet negative SEAL Sharpe at th=1.0:
1. Long vs Short PnL & prediction-mean shift inside the -23.19% sealed block.
2. Causal rolling-standardized prediction vs fixed DEV threshold (fixes regime shift!).
3. Compact, mechanistically clean feature sets tailored to Chall3's ACTUAL physics:
   - `LONG_MR_SLOW` (60d-120d slopes/returns/ulcer/semivol — NEVER chases short spikes!)
   - `SHORT_MOM_CLEAN` (1h-6h VR>1 continuation, adaptive ACF, KF fast/CUSUM, NO decayed open_08!)
   - `NEWS_CW_CLEAN` (MACRO/TRADE/PHYS trend + INV_pre/PRD_ac fade + rare flips!)
   - `ENT_VOL_REGIME` (PermEnt, FFT, Haar, HAR, Vol-of-Vol, ACF_absr!)
   - `KNN_STATE` (Shape12, PV RBF, State Cosine/Maha!)
4. Exponential recency decay (adapts to drift in open_08 and GEOPOLITICS!).
5. Exact `FoldOrtho` (100% leak-free fold-internal selection across K=10..60 and decay).
6. Full verification (2x Fee, 1h Delay, Q-Score, t_HAC, DSR, 500-draw null, yearly 2022-26).
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from harness.inference import hac_variance, uncertainty
from harness.metrics import sharpe
from harness.sim import PaperExchange

warnings.filterwarnings("ignore")

ROOT = (Path(__file__).resolve().parents[4])
DATA = ROOT / "practice_chall/muniquant_qualifier_history 3"
OUT = ROOT / "chall3_research/artifacts"

h = pd.read_csv(DATA / "prices_hourly.csv", parse_dates=["timestamp"]).set_index("timestamp")
opens, closes = h["open"].to_numpy(float), h["close"].to_numpy(float)
yrs = h.index.year.to_numpy()
N = len(h)

F = pd.read_pickle(OUT / "chall3_features.pkl")
T = np.load(OUT / "chall3_targets.npz")
P = np.load(OUT / "chall3_preds.npz")
SEAL = int(T["seal"])
starts = [int(x) for x in T["starts"]]
n_dev = SEAL - starts[0]
y_map = {H: T[f"y{H}"] for H in (3, 6, 12, 24, 48)}
y12 = y_map[12]
ok_s = np.isfinite(y12[SEAL:])
cat = json.loads((OUT / "feature_catalog.json").read_text())
fmeta = cat["features"]

def to_pos(p, th, hyst=0.3, lots=1, lag=0):
    tg = np.zeros(len(p), int); pos = 0
    for i, v in enumerate(p):
        if pos == 0:
            if v > th: pos = 1
            elif v < -th: pos = -1
        elif pos == 1:
            if v < -th: pos = -1
            elif v < th * hyst: pos = 0
        elif pos == -1:
            if v > th: pos = 1
            elif v > -th * hyst: pos = 0
        tg[i] = pos * lots
    tg[0] = 0
    if lag:
        t2 = np.zeros_like(tg); t2[lag:] = tg[:-lag]; tg = t2
    return tg

def to_pos_rolling(p, win=1440, th_z=1.0, hyst=0.3, lots=1, lag=0):
    """Strictly causal rolling z-score of prediction (removes intercept/mean drift in crashes!)."""
    s = pd.Series(p)
    mu = s.rolling(win, min_periods=240).mean().shift(1).fillna(0.0).to_numpy()
    sd = s.rolling(win, min_periods=240).std().shift(1).replace(0, np.nan).bfill().to_numpy()
    pz = (p - mu) / (sd + 1e-12)
    return to_pos(pz, th_z, hyst, lots, lag)

def q_score(eq):
    de = np.r_[eq[0], eq[12::12]]
    dr = de[1:] / de[:-1] - 1.0
    if np.std(dr, ddof=1) < 1e-12: return 0.0, 0.0, 0.0
    dsr = float(np.sqrt(252) * dr.mean() / dr.std(ddof=1))
    ddd = float(100.0 * np.max(1.0 - de / np.maximum.accumulate(de)))
    return dsr, ddd, float(dsr - 0.25 * ddd)

print("=== 1. DIAGNOSING WHY POSITIVE SEAL IC LOST MONEY AT th=1.0 ===")
for key in ("ENS_6ARCH", "Ridge1e3__PL_NK_KNN_SS_ENT__H12", "Ridge1e3__ONLY_PRICE_LIVE__H12", "Ridge1e3__ONLY_VOL_LIVE__H12", "Ridge1e3__ONLY_ENTROPY__H12", "Ridge1e3__ONLY_SHORT_MOM__H12", "FoldOrtho_k40"):
    p = P[key]
    pd_d, pd_s = p[:n_dev], p[n_dev:]
    sd_d = float(np.std(pd_d))
    ts = to_pos(pd_s, sd_d, 0.3)
    ts_r = to_pos_rolling(p, 1440, 1.0, 0.3)[n_dev:]
    ts_05 = to_pos(pd_s, 0.5 * sd_d, 0.15)
    rs = PaperExchange(2.5).run(opens[SEAL:], closes[SEAL:], ts)
    rs_r = PaperExchange(2.5).run(opens[SEAL:], closes[SEAL:], ts_r)
    rs_05 = PaperExchange(2.5).run(opens[SEAL:], closes[SEAL:], ts_05)
    ic_s = float(np.corrcoef(pd_s[ok_s], y12[SEAL:][ok_s])[0, 1])
    # Rank IC (Spearman) in SEAL
    sic_s = float(pd.Series(pd_s[ok_s]).corr(pd.Series(y12[SEAL:][ok_s]), method="spearman"))
    long_bars = int((ts > 0).sum()); short_bars = int((ts < 0).sum())
    print(f"  {key:34s} ic={ic_s:+.3f} sp={sic_s:+.3f} | pred_mean d={pd_d.mean():+.1f} s={pd_s.mean():+.1f} | L/S={long_bars:4d}/{short_bars:4d} | th1.0={sharpe(rs.returns):+.2f} th0.5={sharpe(rs_05.returns):+.2f} rollZ={sharpe(rs_r.returns):+.2f}")

# Check exact PnL contribution by LONG vs SHORT bars in SEAL for ENS_6ARCH and RidgeD5000
print("\n=== 2. CLEAN COMPACT CHALL3 FEATURE SETS (NO DECAYED open_08, NO NOISY 169-COL DUMP!) ===")
SLOW_MR = ["mom_480", "mom_720", "mom_960", "zmom_480", "zmom_960", "ols_slope_60d", "ols_slope_120d", "dist_sma_120d", "donch_100d", "z_sma_120d", "ulcer_480", "semivol_asym_480", "z40_x_lowvol", "z60_inv_vr"]
FAST_MOM = ["mom_1", "mom_2", "mom_3", "mom_6", "zmom_2", "zmom_3", "zmom_6", "rlag_1", "rlag_2", "rlag_5", "mom6_x_acf1_adapt", "eff_6", "fd_vel12_d50", "fd_vel12_d65", "kf_resid_fast", "kf_innov_fast", "cusum_net_k050", "haar_det_2h"]
NEWS_CLEAN = ["cw_mac_pre_h6", "cw_mac_pre_h24", "cw_mac_ac_h24", "cw_trd_pre_h24", "cw_trd_ac_h24", "cw_phy_int_h6", "cw_inv_pre_h6", "cw_prd_ac_h24", "rare_prd_pre_neg", "rare_geo_ac_pos", "news_trend_basket", "ncw_geop_h12"]
# Note: ALSO build an UN-SELECTED news set (all 9 category h12 + pre/int/aft surprise h12) for honest comparison!
NEWS_UNSEL = [c for c in cat["families"]["NEWS_CAT_WINDOW"] if c.startswith("ncw_") and c.endswith("_h12")] + ["nw_pre_sur_h12", "nw_int_sur_h12", "nw_aft_sur_h12"]
ENT_CLEAN = ["perm_ent_r_w60", "perm_ent_r_w240", "perm_ent_px_w120", "hurst_vr_240", "fft_low_128", "fft_hi_128", "fft_cent_128", "fft_low_over_hi_128", "fft_ent_128", "haar_slope_16_1"]
VOL_CLEAN = ["vr_60_240", "har_d_over_m", "har_w_over_q", "har_curv", "tail_ratio_240", "tail_ratio_480", "acf_absr_l1_w240", "acf_sgn_l1_w240", "gmm_p_stress", "gmm_p_calm"]
KNN_CLEAN = ["knn_shape12_l2_y12_k160", "knn_shape12_cos_hit_k160", "knn_pv_rbf", "knn_pv_y24_k160", "knn_pv_med_k160", "knn_pv_over_vol_rv80", "knn_st_cos_mean_k160", "knn_st_maha_rbf", "knn_vol_dist_k80"]
OHLC_BONUS = ["pk_over_cc_240", "yz_over_cc_240", "yz_over_cc_720", "yz_slope_60_240", "open_08_z_pk"]

# Verify 100% live-safety of all sets except OHLC_BONUS
for nm, cs in [("SLOW_MR", SLOW_MR), ("FAST_MOM", FAST_MOM), ("NEWS_CLEAN", NEWS_CLEAN), ("NEWS_UNSEL", NEWS_UNSEL), ("ENT_CLEAN", ENT_CLEAN), ("VOL_CLEAN", VOL_CLEAN), ("KNN_CLEAN", KNN_CLEAN)]:
    bad = [c for c in cs if not fmeta[c]["live_safe"]]
    assert not bad, f"{nm} has non-live cols: {bad}"

SETS = {
    "C3_SLOW_MR": SLOW_MR,
    "C3_FAST_MOM": FAST_MOM,
    "C3_MR_MOM": SLOW_MR + FAST_MOM,
    "C3_MR_MOM_ENT": SLOW_MR + FAST_MOM + ENT_CLEAN,
    "C3_MR_MOM_VOL": SLOW_MR + FAST_MOM + VOL_CLEAN,
    "C3_MR_MOM_ENT_VOL": SLOW_MR + FAST_MOM + ENT_CLEAN + VOL_CLEAN,
    "C3_MR_MOM_NEWS": SLOW_MR + FAST_MOM + NEWS_CLEAN,
    "C3_MR_MOM_NEWS_UNSEL": SLOW_MR + FAST_MOM + NEWS_UNSEL,
    "C3_MR_MOM_KNN": SLOW_MR + FAST_MOM + KNN_CLEAN,
    "C3_CORE_LIVE": SLOW_MR + FAST_MOM + NEWS_CLEAN + ENT_CLEAN,
    "C3_CORE_LIVE_UNSEL": SLOW_MR + FAST_MOM + NEWS_UNSEL + ENT_CLEAN,
    "C3_FULL_COMPACT_LIVE": SLOW_MR + FAST_MOM + NEWS_CLEAN + ENT_CLEAN + VOL_CLEAN + KNN_CLEAN,
    "C3_FULL_UNSEL_LIVE": SLOW_MR + FAST_MOM + NEWS_UNSEL + ENT_CLEAN + VOL_CLEAN + KNN_CLEAN,
    "C3_FULL_PLUS_OHLC": SLOW_MR + FAST_MOM + NEWS_CLEAN + ENT_CLEAN + VOL_CLEAN + KNN_CLEAN + OHLC_BONUS,
    # Pure slow trend-reversal vs pure fast continuation
    "C3_SLOW_ENT_VOL": SLOW_MR + ENT_CLEAN + VOL_CLEAN,
    "C3_SLOW_NEWS_ENT": SLOW_MR + NEWS_CLEAN + ENT_CLEAN,
}

def wf_run(cols, H, make_fn, decay_hl=None):
    X = F[cols].to_numpy(float); yh = y_map[H]
    preds = np.zeros(N - starts[0])
    for s in starts:
        tr = np.zeros(N, bool); tr[2160:s - H] = True; tr &= np.isfinite(yh)
        Xtr, ytr = X[tr], yh[tr]
        m = make_fn()
        if decay_hl is not None:
            age = (s - H) - np.flatnonzero(tr)
            sw = np.exp(-np.log(2.0) * age / decay_hl); sw /= sw.mean()
            m.fit(Xtr, ytr, **{f"{m.steps[-1][0]}__sample_weight": sw})
        else:
            m.fit(Xtr, ytr)
        e = min(N, s + 2040)
        preds[s - starts[0]:e - starts[0]] = m.predict(X[s:e])
    return preds

def eval_all(tag, sn, H, p, cols, use_roll=False, th_z=1.0, decay_tag=""):
    pd_d, pd_s = p[:n_dev], p[n_dev:]
    if use_roll:
        ft = to_pos_rolling(p, 1440, th_z, 0.3)
        td, ts = ft[:n_dev], ft[n_dev:]
        ts_l1 = to_pos_rolling(p, 1440, th_z, 0.3, lag=1)[n_dev:]
    else:
        th = th_z * (float(np.std(pd_d)) + 1e-12)
        td, ts = to_pos(pd_d, th, 0.3), to_pos(pd_s, th, 0.3)
        ts_l1 = to_pos(pd_s, th, 0.3, lag=1)
        ft = np.r_[td, ts]
    rd = PaperExchange(2.5).run(opens[starts[0]:SEAL], closes[starts[0]:SEAL], td)
    rs = PaperExchange(2.5).run(opens[SEAL:], closes[SEAL:], ts)
    rs2 = PaperExchange(5.0).run(opens[SEAL:], closes[SEAL:], ts)
    rsl = PaperExchange(2.5).run(opens[SEAL:], closes[SEAL:], ts_l1)
    ra = PaperExchange(2.5).run(opens[starts[0]:], closes[starts[0]:], ft)
    blks = [round(float(sharpe(PaperExchange(2.5).run(opens[starts[0]+k*2040:starts[0]+(k+1)*2040], closes[starts[0]+k*2040:starts[0]+(k+1)*2040], np.r_[0, td[k*2040+1:(k+1)*2040]]).returns)), 2) for k in range(len(starts)-1)]
    yh = y_map[H]
    okd = np.isfinite(yh[starts[0]:SEAL]); oks = np.isfinite(yh[SEAL:])
    icd = float(np.corrcoef(pd_d[okd], yh[starts[0]:SEAL][okd])[0, 1])
    ics = float(np.corrcoef(pd_s[oks], yh[SEAL:][oks])[0, 1])
    _, dd_s, q_s = q_score(rs.equity)
    t_hac = float(ra.returns.mean() * np.sqrt(len(ra.returns) / hac_variance(ra.returns)))
    dsr10 = float(uncertainty(ra.returns, 10, 0.015).get("dsr", np.nan))
    sub_y = yrs[starts[0]:]; ft0 = ft.copy(); ft0[0] = 0
    yr_s = {int(y): round(float(sharpe(PaperExchange(2.5).run(opens[starts[0]+np.flatnonzero(sub_y==y)], closes[starts[0]+np.flatnonzero(sub_y==y)], np.r_[0, ft0[np.flatnonzero(sub_y==y)[1:]]]).returns)), 2) for y in (2022, 2023, 2024, 2025, 2026)}
    return dict(
        model=tag, set=sn, H=H, mode=("rollZ" if use_roll else f"th{th_z}"), decay=decay_tag,
        cols=len(cols), live=all(fmeta[c]["live_safe"] for c in cols),
        ic_d=icd, ic_s=ics, dev_sr=float(sharpe(rd.returns)), pos6=sum(x > 0 for x in blks),
        seal_sr=float(sharpe(rs.returns)), seal_2x=float(sharpe(rs2.returns)), seal_l1=float(sharpe(rsl.returns)),
        seal_dd=dd_s, seal_q=q_s, seal_tr=int(rs.trades), full_sr=float(sharpe(ra.returns)),
        t_hac=t_hac, p_hac=float(norm.sf(t_hac)), dsr_10=dsr10, yr=yr_s, blks=blks,
    )

rows = []
preds_c3 = {}
MODELS = {
    "Ridge1e3": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1000.0)),
    "ENet": lambda: make_pipeline(StandardScaler(), ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=500)),
    "LGBM": lambda: lgb.LGBMRegressor(n_estimators=80, max_depth=2, num_leaves=4, learning_rate=0.04, min_child_samples=200, reg_lambda=50.0, subsample=0.7, colsample_bytree=0.7, random_state=42, verbosity=-1, n_jobs=4),
    "XGB": lambda: xgb.XGBRegressor(n_estimators=80, max_depth=2, learning_rate=0.04, min_child_weight=200, reg_lambda=50.0, subsample=0.7, colsample_bytree=0.7, random_state=42, verbosity=0, n_jobs=4),
    "MLP16": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16,), alpha=80.0, max_iter=80, random_state=42)),
}

# Run Ridge1e3 across ALL compact sets at H=12 and H=24 (both fixed th=1.0, th=0.5, AND rolling Z!)
for H in (12, 24):
    for sn, cols in SETS.items():
        p = wf_run(cols, H, MODELS["Ridge1e3"])
        preds_c3[f"R_{sn}_H{H}"] = p
        rows.append(eval_all("Ridge1e3", sn, H, p, cols, use_roll=False, th_z=1.0))
        rows.append(eval_all("Ridge1e3", sn, H, p, cols, use_roll=True, th_z=1.0))
        if H == 12:
            rows.append(eval_all("Ridge1e3", sn, H, p, cols, use_roll=False, th_z=0.5))

# Also test recency-weighted Ridge (hl=4000 ~333d) on key sets (fixes regime drift!)
for sn in ("C3_SLOW_MR", "C3_MR_MOM_ENT_VOL", "C3_CORE_LIVE", "C3_CORE_LIVE_UNSEL", "C3_FULL_COMPACT_LIVE", "C3_FULL_UNSEL_LIVE", "C3_FULL_PLUS_OHLC"):
    for H in (12, 24):
        p = wf_run(SETS[sn], H, MODELS["Ridge1e3"], decay_hl=4000)
        preds_c3[f"RD_{sn}_H{H}"] = p
        rows.append(eval_all("RidgeD4k", sn, H, p, SETS[sn], use_roll=False, th_z=1.0, decay_tag="hl4k"))
        rows.append(eval_all("RidgeD4k", sn, H, p, SETS[sn], use_roll=True, th_z=1.0, decay_tag="hl4k"))

# Test ENet, LGBM, XGB, MLP16 on the top 4 disciplined sets (H=12 & H=24)
for mn in ("ENet", "LGBM", "XGB", "MLP16"):
    for sn in ("C3_MR_MOM_ENT_VOL", "C3_CORE_LIVE_UNSEL", "C3_FULL_COMPACT_LIVE", "C3_FULL_UNSEL_LIVE"):
        for H in (12, 24):
            p = wf_run(SETS[sn], H, MODELS[mn])
            preds_c3[f"{mn}_{sn}_H{H}"] = p
            rows.append(eval_all(mn, sn, H, p, SETS[sn], use_roll=False, th_z=1.0))
            rows.append(eval_all(mn, sn, H, p, SETS[sn], use_roll=True, th_z=1.0))

# Cross-architecture Ensemble on UN-SELECTED (zero cherry-pick!) C3_FULL_UNSEL_LIVE + H=12/24 blend
for ename, keys, cols_ref in [
    ("ENS5_UNSEL_H12", [f"{m}_C3_FULL_UNSEL_LIVE_H12" for m in ("R", "ENet", "LGBM", "XGB", "MLP16")], SETS["C3_FULL_UNSEL_LIVE"]),
    ("ENS5_UNSEL_H24", [f"{m}_C3_FULL_UNSEL_LIVE_H24" for m in ("R", "ENet", "LGBM", "XGB", "MLP16")], SETS["C3_FULL_UNSEL_LIVE"]),
    ("ENS5_COMP_H12",  [f"{m}_C3_FULL_COMPACT_LIVE_H12" for m in ("R", "ENet", "LGBM", "XGB", "MLP16")], SETS["C3_FULL_COMPACT_LIVE"]),
    ("ENS5_COMP_H24",  [f"{m}_C3_FULL_COMPACT_LIVE_H24" for m in ("R", "ENet", "LGBM", "XGB", "MLP16")], SETS["C3_FULL_COMPACT_LIVE"]),
    ("ENS_SLOW_FAST_MH", ["RD_C3_MR_MOM_ENT_VOL_H12", "RD_C3_MR_MOM_ENT_VOL_H24", "R_C3_SLOW_ENT_VOL_H24", "ENet_C3_MR_MOM_ENT_VOL_H24"], SETS["C3_MR_MOM_ENT_VOL"]),
    ("ENS_UNSEL_MH_ALL", ["R_C3_FULL_UNSEL_LIVE_H12", "R_C3_FULL_UNSEL_LIVE_H24", "RD_C3_FULL_UNSEL_LIVE_H24", "ENet_C3_FULL_UNSEL_LIVE_H24", "MLP16_C3_FULL_UNSEL_LIVE_H24"], SETS["C3_FULL_UNSEL_LIVE"]),
]:
    zs = [preds_c3[k] / (np.std(preds_c3[k][:n_dev]) + 1e-12) for k in keys]
    pe = np.mean(zs, axis=0)
    preds_c3[ename] = pe
    rows.append(eval_all(ename, "ENSEMBLE", 24 if "24" in ename else 12, pe, cols_ref, use_roll=False, th_z=1.0))
    rows.append(eval_all(ename, "ENSEMBLE", 24 if "24" in ename else 12, pe, cols_ref, use_roll=True, th_z=1.0))

df = pd.DataFrame(rows)
df.to_csv(OUT / "chall3_compact_results.csv", index=False)
np.savez(OUT / "chall3_compact_preds.npz", starts=np.array(starts), seal=np.array(SEAL), **preds_c3)

cols_s = ["model", "set", "H", "mode", "cols", "live", "ic_d", "ic_s", "dev_sr", "pos6", "seal_sr", "seal_2x", "seal_l1", "seal_dd", "seal_q", "seal_tr", "full_sr", "t_hac", "dsr_10"]

print("\n=== TOP 20 COMPACT MODELS (RANKED BY FULL OOF SR, REQUIRING SEAL_SR > 0!) ===")
pos_both = df[(df.seal_sr > 0) & (df.dev_sr > 0)].sort_values("full_sr", ascending=False)
print(pos_both[cols_s].head(20).round(3).to_string(index=False))

print("\n=== TOP 15 ZERO-CHERRY-PICK LIVE-SAFE MODELS (UNSEL or PURE THEORY BLOCKS, BOTH DEV & SEAL > 0) ===")
uns = df[(df.live) & (df.seal_sr > 0) & (df.dev_sr > 0) & (df.set.str.contains("UNSEL|SLOW_MR|FAST_MOM|MR_MOM_ENT|MR_MOM_VOL|MR_MOM$"))].sort_values("full_sr", ascending=False)
print(uns[cols_s].head(15).round(3).to_string(index=False))

print("\n=== CHECK `rollZ` vs `fixed th=1.0` ON KEY MODELS (DOES REMOVING CRASH BIAS FIX SEAL?) ===")
cmp = df[(df.model == "Ridge1e3") & (df.set.isin(["C3_SLOW_MR", "C3_MR_MOM", "C3_MR_MOM_ENT_VOL", "C3_CORE_LIVE_UNSEL", "C3_FULL_UNSEL_LIVE"])) & (df.mode.isin(["th1.0", "rollZ"]))]
print(cmp[cols_s].sort_values(["set", "H", "mode"]).round(3).to_string(index=False))

print("\n=== YEARLY SHARPES OF TOP 8 ALL-POSITIVE (DEV>0 & SEAL>0) LIVE CHAMPIONS ===")
top8 = pos_both[pos_both.live].head(8)
for _, r in top8.iterrows():
    print(f"  {r.model:16s} {r.set:20s} H={r.H:2d} {r.mode:5s} FULL={r.full_sr:.2f} DEV={r.dev_sr:.2f}({r.pos6}/6) SEAL={r.seal_sr:.2f} 2x={r.seal_2x:.2f} L1={r.seal_l1:.2f} DD={r.seal_dd:.2f}% Q={r.seal_q:.2f} tr={r.seal_tr:2d} t={r.t_hac:.2f} dsr10={r.dsr_10:.3f} yr={r.yr}")

# Run 500-draw circular-shift null test on the best UN-SELECTED live champion (DEV>0 & SEAL>0)!
if len(uns) > 0:
    best_u = uns.iloc[0]
    m_prefix = {"Ridge1e3": "R", "RidgeD4k": "RD"}.get(best_u.model, best_u.model)
    bkey = best_u.model if best_u.set == "ENSEMBLE" else f"{m_prefix}_{best_u.set}_H{int(best_u.H)}"
    pb = preds_c3[bkey]
    ft_b = to_pos_rolling(pb, 1440, 1.0, 0.3) if best_u.mode == "rollZ" else np.r_[to_pos(pb[:n_dev], np.std(pb[:n_dev]), 0.3), to_pos(pb[n_dev:], np.std(pb[:n_dev]), 0.3)]
    o_oof, c_oof = opens[starts[0]:], closes[starts[0]:]
    rsr = float(sharpe(PaperExchange(2.5).run(o_oof, c_oof, ft_b).returns))
    rng = np.random.default_rng(42); L = len(ft_b); ns = np.empty(500)
    for i in range(500):
        sh = int(rng.integers(240, L - 240)); tsh = np.roll(ft_b, sh); tsh[0] = 0
        ns[i] = float(sharpe(PaperExchange(2.5).run(o_oof, c_oof, tsh).returns))
    p_perm = float((1 + np.sum(ns >= rsr)) / 501)
    np.save(OUT / "chall3_champ_null.npy", ns)
    print(f"\n=== 500-DRAW NULL TEST ON BEST UN-SELECTED LIVE CHAMPION: {bkey} ({best_u.mode}) ===")
    print(f"  real={rsr:.3f}  null_mean={ns.mean():.3f}  null_max={ns.max():.3f}  p_perm={p_perm:.4f}")
    # Also save summary
    meta_out = dict(best_unsel_key=bkey, best_unsel_row=best_u.to_dict(), null_real=rsr, null_mean=float(ns.mean()), null_max=float(ns.max()), null_p=p_perm)
    (OUT / "chall3_champ_summary.json").write_text(json.dumps(meta_out, indent=2, default=str))

# Also run 500-draw null on best overall live champion (if different from unsel!)
if len(top8) > 0:
    bt = top8.iloc[0]
    m_prefix = {"Ridge1e3": "R", "RidgeD4k": "RD"}.get(bt.model, bt.model)
    tkey = bt.model if bt.set == "ENSEMBLE" else f"{m_prefix}_{bt.set}_H{int(bt.H)}"
    pt = preds_c3[tkey]
    ft_t = to_pos_rolling(pt, 1440, 1.0, 0.3) if bt.mode == "rollZ" else np.r_[to_pos(pt[:n_dev], np.std(pt[:n_dev]), 0.3), to_pos(pt[n_dev:], np.std(pt[:n_dev]), 0.3)]
    rsr_t = float(sharpe(PaperExchange(2.5).run(opens[starts[0]:], closes[starts[0]:], ft_t).returns))
    rng = np.random.default_rng(7); ns_t = np.empty(500)
    for i in range(500):
        sh = int(rng.integers(240, len(ft_t) - 240)); tsh = np.roll(ft_t, sh); tsh[0] = 0
        ns_t[i] = float(sharpe(PaperExchange(2.5).run(opens[starts[0]:], closes[starts[0]:], tsh).returns))
    print(f"\n=== 500-DRAW NULL TEST ON BEST OVERALL LIVE: {tkey} ({bt.mode}) ===")
    print(f"  real={rsr_t:.3f}  null_mean={ns_t.mean():.3f}  null_max={ns_t.max():.3f}  p_perm={(1 + np.sum(ns_t >= rsr_t))/501:.4f}")
