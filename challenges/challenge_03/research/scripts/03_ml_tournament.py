"""Step 3: Comprehensive, CPU-polite, strictly causal ML tournament, orthogonality audit,
multi-horizon scan, recency-decay test, and 500-draw null test for Challenge 3.

Uses <= 4 CPU threads to avoid disturbing other running processes on this machine.
Saves ALL structured tables, predictions, and JSON summaries to `challenges/challenge_03/research/artifacts/`
so other agents can read and reuse everything directly.
"""

from __future__ import annotations

import json
import os
import time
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
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from harness.inference import hac_variance, uncertainty
from harness.metrics import sharpe
from harness.sim import PaperExchange

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "challenges/challenge_03"
OUT = ROOT / "challenges/challenge_03/research/artifacts"

t0 = time.time()
print("=== LOADING CHALLENGE 3 DATA & MASTER FEATURES ===")
h = pd.read_csv(DATA / "prices_hourly.csv", parse_dates=["timestamp"]).set_index("timestamp")
opens, closes = h["open"].to_numpy(float), h["close"].to_numpy(float)
yrs = h.index.year.to_numpy()
N = len(h)

F = pd.read_pickle(OUT / "chall3_features.pkl")
T = np.load(OUT / "chall3_targets.npz")
SEAL = int(T["seal"])
starts = [int(x) for x in T["starts"]]
cat_json = json.loads((OUT / "feature_catalog.json").read_text())
fams = cat_json["families"]
fmeta = cat_json["features"]
print(f"  F shape={F.shape}, SEAL={SEAL} ({h.index[SEAL]}), starts={starts}")

y_map = {H: T[f"y{H}"] for H in (1, 3, 6, 12, 24, 48, 120)}
y12 = y_map[12]
ok_dev = np.arange(starts[0], SEAL)
ok_s = np.isfinite(y12[SEAL:])
y_dev_12 = y12[starts[0]:SEAL]
y_seal_12 = y12[SEAL:]

# ==============================================================================
# 1. FULL STANDALONE MULTI-HORIZON IC AUDIT (ALL FEATURES!)
# ==============================================================================
print("\n[1/6] Multi-horizon standalone IC audit (H=3,6,12,24,48)...", flush=True)
ic_rows = []
for c in F.columns:
    xv_d = F[c].to_numpy(float)[starts[0]:SEAL]
    xv_s = F[c].to_numpy(float)[SEAL:]
    if xv_d.std() < 1e-12:
        continue
    row = dict(feature=c, family=fmeta[c]["family"], live_safe=fmeta[c]["live_safe"])
    for H in (3, 6, 12, 24, 48):
        yh = y_map[H]
        yd = yh[starts[0]:SEAL]
        ys = yh[SEAL:]
        okd = np.isfinite(yd); oks = np.isfinite(ys)
        cd = float(np.corrcoef(xv_d[okd], yd[okd])[0, 1]) if xv_d[okd].std() > 1e-12 else 0.0
        cs = float(np.corrcoef(xv_s[oks], ys[oks])[0, 1]) if xv_s[oks].std() > 1e-12 else 0.0
        row[f"ic{H}_d"] = cd
        row[f"ic{H}_s"] = cs
        if H == 12:
            row["t12_d"] = cd * np.sqrt(okd.sum() / 12.0)
    row["same_sign_12"] = bool(row["ic12_d"] * row["ic12_s"] > 0)
    row["same_sign_24"] = bool(row["ic24_d"] * row["ic24_s"] > 0)
    ic_rows.append(row)

ic_df = pd.DataFrame(ic_rows)
ic_df["abs_t12"] = ic_df["t12_d"].abs()
ic_df.sort_values("abs_t12", ascending=False).drop(columns="abs_t12").to_csv(OUT / "chall3_standalone_ic.csv", index=False)

print("=== TOP 25 STANDALONE FEATURES (H=12, SAME SIGN IN BOTH DEV & SEAL!) ===")
print(ic_df[ic_df.same_sign_12].sort_values("abs_t12", ascending=False).head(25)[
    ["family", "live_safe", "feature", "ic3_d", "ic6_d", "ic12_d", "t12_d", "ic12_s", "ic24_d", "ic24_s"]
].round(4).to_string(index=False))

print("\n=== TOP 15 BY FAMILY (BEST |t12_d| WITH SAME SIGN IN SEAL) ===")
for fam in fams:
    sub = ic_df[(ic_df.family == fam) & (ic_df.same_sign_12)].sort_values("abs_t12", ascending=False).head(3)
    if len(sub):
        print(f"  [{fam}]")
        for _, r in sub.iterrows():
            print(f"    {r.feature:28s} live={str(r.live_safe):5s} ic6={r.ic6_d:+.4f} ic12={r.ic12_d:+.4f}/{r.ic12_s:+.4f} (t={r.t12_d:+.2f}) ic24={r.ic24_d:+.4f}/{r.ic24_s:+.4f}")

# ==============================================================================
# 2. DEFINE FEATURE SETS (strictly disciplined, zero SEAL peeking!)
# ==============================================================================
SHORT = fams["SHORT_MOM"]
LONG = fams["LONG_MR"]
PRICE_LIVE = sorted(set(SHORT + LONG))
VOL_LIVE = fams["VOL_GEOM_LIVE"]
VOL_OHLC = fams["VOL_OHLC_SPREAD"]
FRAC = fams["FRACDIFF"]
SS = fams["STATE_SPACE"]
ENT = fams["ENTROPY_SPECTRAL"]
TUG = fams["SESSION_TUG"]
NEWS_ALL = fams["NEWS_CAT_WINDOW"]
MIX = fams["MIXED_NEWS_PRICE"]
KNN_ALL = fams["NYANP_KNN"]

# Compact theory-based news sets (NO cherry-picking individual lags from SEAL!)
NEWS_KEY_SUR = [c for c in NEWS_ALL if c.startswith("ncw_") and (c.endswith("_h12") or c.endswith("_vel"))] + [
    "n_count", "n_net", "n_disagree", "nw_pre_sur_h12", "nw_int_sur_h12", "nw_aft_sur_h12", "hwk_burst", "news_cat_entropy_24", "news_fresh_minus_raw",
]
NEWS_CW_CORE = [c for c in NEWS_ALL if c.startswith("cw_") and c.endswith("_h24")] + [c for c in NEWS_ALL if c.startswith("rare_")] + ["n_count", "n_disagree", "hwk_burst", "news_cat_entropy_24"]
NEWS_TREND_FADE = ["news_trend_basket", "news_fade_basket", "news_trend_minus_fade", "ncw_phys_h12", "ncw_macr_h12", "ncw_trad_h12", "ncw_inve_h12", "ncw_geop_h12", "cw_prd_ac_h24", "cw_mac_pre_h6", "cw_phy_int_h6", "cw_inv_pre_h6"]
KNN_CORE = [
    "knn_pv_mean_k80", "knn_pv_mean_k160", "knn_pv_med_k80", "knn_pv_hit_k160", "knn_pv_sr_k160",
    "knn_np_mean_k80", "knn_np_mean_k160", "knn_np_med_k80", "knn_np_hit_k160", "knn_np_sr_k160",
    "knn_news_cos_mean_k160", "knn_st_cos_mean_k160", "knn_st_maha_rbf", "knn_shape12_cos_y12_k160",
    "knn_vol_rv_k80", "knn_vol_dist_k80", "knn_pv_over_vol_rv80", "knn_np_over_vol_rv80",
]
ENT_CORE = ["perm_ent_r_w240", "perm_ent_px_w120", "hurst_vr_240", "fft_low_128", "fft_hi_128", "fft_cent_128", "fft_ent_128", "haar_slope_16_1"]
YZ_CORE = ["yz_over_cc_720", "yz_over_cc_240", "yz_slope_60_240", "yz_curv", "open_08_z_pk", "wq_alpha6_36"]

# Verify live_safe flag!
SETS = {
    # Standalone single families
    "ONLY_SHORT_MOM": SHORT,
    "ONLY_LONG_MR": LONG,
    "ONLY_PRICE_LIVE": PRICE_LIVE,
    "ONLY_VOL_LIVE": VOL_LIVE,
    "ONLY_VOL_OHLC": VOL_OHLC,
    "ONLY_FRACDIFF": FRAC,
    "ONLY_STATE_SPACE": SS,
    "ONLY_ENTROPY": ENT,
    "ONLY_SESSION_TUG": TUG,
    "ONLY_NEWS_ALL": NEWS_ALL,
    "ONLY_NEWS_KEY_SUR": NEWS_KEY_SUR,
    "ONLY_NEWS_CW_CORE": NEWS_CW_CORE,
    "ONLY_MIXED": MIX,
    "ONLY_KNN_CORE": KNN_CORE,
    # Incremental live-safe stack
    "PL_NEWS_KEY": sorted(set(PRICE_LIVE + NEWS_KEY_SUR)),
    "PL_NEWS_CW": sorted(set(PRICE_LIVE + NEWS_CW_CORE)),
    "PL_NEWS_TF": sorted(set(PRICE_LIVE + NEWS_TREND_FADE)),
    "PL_NEWS_ALL": sorted(set(PRICE_LIVE + NEWS_ALL)),
    "PL_KNN": sorted(set(PRICE_LIVE + KNN_CORE)),
    "PL_SS": sorted(set(PRICE_LIVE + SS)),
    "PL_FRAC": sorted(set(PRICE_LIVE + FRAC)),
    "PL_ENT": sorted(set(PRICE_LIVE + ENT_CORE)),
    "PL_TUG": sorted(set(PRICE_LIVE + TUG)),
    "PL_MIX": sorted(set(PRICE_LIVE + MIX)),
    "PL_TF_KNN": sorted(set(PRICE_LIVE + NEWS_TREND_FADE + KNN_CORE)),
    "PL_NK_KNN": sorted(set(PRICE_LIVE + NEWS_KEY_SUR + KNN_CORE)),
    "PL_NK_KNN_SS": sorted(set(PRICE_LIVE + NEWS_KEY_SUR + KNN_CORE + SS)),
    "PL_NK_KNN_ENT": sorted(set(PRICE_LIVE + NEWS_KEY_SUR + KNN_CORE + ENT_CORE)),
    "PL_NK_KNN_SS_ENT": sorted(set(PRICE_LIVE + NEWS_KEY_SUR + KNN_CORE + SS + ENT_CORE)),
    "PL_TF_KNN_SS_ENT": sorted(set(PRICE_LIVE + NEWS_TREND_FADE + KNN_CORE + SS + ENT_CORE)),
    "PL_NK_KNN_SS_ENT_FRAC": sorted(set(PRICE_LIVE + NEWS_KEY_SUR + KNN_CORE + SS + ENT_CORE + FRAC)),
    # Historical-only OHLC/spread comparison (explicitly tagged NOT live-safe!)
    "PL_NK_KNN_OHLC": sorted(set(PRICE_LIVE + NEWS_KEY_SUR + KNN_CORE + YZ_CORE)),
    "ALL_FEATURES_DUMP": list(F.columns),
}

def set_is_live_safe(cols: list[str]) -> bool:
    return all(fmeta[c]["live_safe"] for c in cols)

# ==============================================================================
# 3. EVALUATION HELPERS (exact PaperExchange, Qualifier Q-Score, HAC, DSR)
# ==============================================================================
def to_pos(p: np.ndarray, th: float, hyst: float = 0.3, lots: int = 1, lag: int = 0) -> np.ndarray:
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

def q_score(eq: np.ndarray) -> tuple[float, float, float]:
    de = np.r_[eq[0], eq[12::12]]
    dr = de[1:] / de[:-1] - 1.0
    if np.std(dr, ddof=1) < 1e-12:
        return 0.0, 0.0, 0.0
    dsr = float(np.sqrt(252) * dr.mean() / dr.std(ddof=1))
    ddd = float(100.0 * np.max(1.0 - de / np.maximum.accumulate(de)))
    return dsr, ddd, float(dsr - 0.25 * ddd)

def eval_preds(tag: str, set_name: str, H: int, preds: np.ndarray, cols: list[str], th_z: float = 1.0, lots: int = 1) -> dict:
    n_dev = SEAL - starts[0]
    pd_dev, pd_seal = preds[:n_dev], preds[n_dev:]
    th = th_z * (float(np.std(pd_dev)) + 1e-12)
    td = to_pos(pd_dev, th, 0.3, lots)
    ts = to_pos(pd_seal, th, 0.3, lots)
    ts_l1 = to_pos(pd_seal, th, 0.3, lots, lag=1)
    rd = PaperExchange(2.5).run(opens[starts[0]:SEAL], closes[starts[0]:SEAL], td)
    rs = PaperExchange(2.5).run(opens[SEAL:], closes[SEAL:], ts)
    rs2 = PaperExchange(5.0).run(opens[SEAL:], closes[SEAL:], ts)
    rs3 = PaperExchange(7.5).run(opens[SEAL:], closes[SEAL:], ts)
    rsl = PaperExchange(2.5).run(opens[SEAL:], closes[SEAL:], ts_l1)
    ra = PaperExchange(2.5).run(opens[starts[0]:], closes[starts[0]:], np.r_[td, ts])
    n_blks = len(starts) - 1
    blks = []
    for k in range(n_blks):
        a, b = k * 2040, (k + 1) * 2040
        rk = PaperExchange(2.5).run(opens[starts[0] + a:starts[0] + b], closes[starts[0] + a:starts[0] + b], np.r_[0, td[a + 1:b]]).returns
        blks.append(round(float(sharpe(rk)), 2))
    ic_d = float(np.corrcoef(pd_dev, y_dev_12)[0, 1]) if np.std(pd_dev) > 0 else 0.0
    ic_s = float(np.corrcoef(pd_seal[ok_s], y_seal_12[ok_s])[0, 1]) if np.std(pd_seal[ok_s]) > 0 else 0.0
    yh = y_map[H]
    oksh = np.isfinite(yh[SEAL:])
    ich_d = float(np.corrcoef(pd_dev[np.isfinite(yh[starts[0]:SEAL])], yh[starts[0]:SEAL][np.isfinite(yh[starts[0]:SEAL])])[0, 1]) if np.std(pd_dev) > 0 else 0.0
    ich_s = float(np.corrcoef(pd_seal[oksh], yh[SEAL:][oksh])[0, 1]) if np.std(pd_seal[oksh]) > 0 else 0.0
    _, dd_s, q_s = q_score(rs.equity)
    _, dd_a, q_a = q_score(ra.equity)
    r = ra.returns
    t_hac = float(r.mean() * np.sqrt(len(r) / hac_variance(r)))
    p_hac = float(norm.sf(t_hac))
    dsr10 = float(uncertainty(r, 10, 0.015).get("dsr", np.nan))
    dsr50 = float(uncertainty(r, 50, 0.015).get("dsr", np.nan))
    sub_y = yrs[starts[0]:]; ft = np.r_[td, ts]; ft[0] = 0
    yr_s = {}
    for y in (2022, 2023, 2024, 2025, 2026):
        ix = np.flatnonzero(sub_y == y)
        if len(ix) > 20:
            yr_s[y] = round(float(sharpe(PaperExchange(2.5).run(opens[starts[0] + ix], closes[starts[0] + ix], np.r_[0, ft[ix[1:]]]).returns)), 2)
    return dict(
        model=tag, set=set_name, H=H, n_cols=len(cols), live_safe=set_is_live_safe(cols),
        ic12_dev=ic_d, ic12_seal=ic_s, ich_dev=ich_d, ich_seal=ich_s,
        dev_sr=float(sharpe(rd.returns)), pos_blks=int(sum(x > 0 for x in blks)), n_blks=n_blks,
        dev_tr=int(rd.trades), seal_sr=float(sharpe(rs.returns)), seal_2x=float(sharpe(rs2.returns)),
        seal_3x=float(sharpe(rs3.returns)), seal_l1=float(sharpe(rsl.returns)),
        seal_dd=dd_s, seal_q=q_s, seal_tr=int(rs.trades), seal_ret=float((rs.equity[-1] / 1e6 - 1) * 100),
        full_sr=float(sharpe(r)), full_dd=dd_a, full_q=q_a, t_hac=t_hac, p_hac=p_hac,
        dsr_10=dsr10, dsr_50=dsr50, yearly=yr_s, blks=blks,
    )

def run_wf(cols: list[str], H: int, make_fn, decay_hl: int | None = None, get_coefs: bool = False):
    X = F[cols].to_numpy(float)
    yh = y_map[H]
    preds = np.zeros(N - starts[0])
    coefs = []
    for s in starts:
        tr = np.zeros(N, bool); tr[2160:s - H] = True; tr &= np.isfinite(yh)
        Xtr, ytr = X[tr], yh[tr]
        m = make_fn()
        if decay_hl is not None:
            age = (s - H) - np.flatnonzero(tr)
            sw = np.exp(-np.log(2.0) * age / decay_hl)
            sw /= sw.mean()
            # Pipeline sample_weight routing
            m.fit(Xtr, ytr, **{f"{m.steps[-1][0]}__sample_weight": sw})
        else:
            m.fit(Xtr, ytr)
        if get_coefs:
            coefs.append(m.steps[-1][1].coef_)
        e = min(N, s + 2040)
        preds[s - starts[0]:e - starts[0]] = m.predict(X[s:e])
    return preds, (np.array(coefs) if get_coefs else None)

# Polite 4-thread model specs
MODELS = {
    "Ridge1e3": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1000.0)),
    "Ridge3e3": lambda: make_pipeline(StandardScaler(), Ridge(alpha=3000.0)),
    "ENet": lambda: make_pipeline(StandardScaler(), ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=500)),
    "LGBM": lambda: lgb.LGBMRegressor(n_estimators=80, max_depth=2, num_leaves=4, learning_rate=0.04, min_child_samples=200, reg_lambda=50.0, subsample=0.7, colsample_bytree=0.7, random_state=42, verbosity=-1, n_jobs=4),
    "XGB": lambda: xgb.XGBRegressor(n_estimators=80, max_depth=2, learning_rate=0.04, min_child_weight=200, reg_lambda=50.0, subsample=0.7, colsample_bytree=0.7, random_state=42, verbosity=0, n_jobs=4),
    "ET4": lambda: ExtraTreesRegressor(n_estimators=80, max_depth=4, min_samples_leaf=150, random_state=42, n_jobs=4),
    "MLP16": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16,), alpha=80.0, max_iter=80, random_state=42)),
}

rows = []
preds_store: dict[str, np.ndarray] = {"starts": np.array(starts, dtype=int), "seal": np.array(SEAL)}

# ==============================================================================
# 2. RIDGE1E3 FULL FAMILY & INCREMENTAL ABLATION (H=12)
# ==============================================================================
print("\n[2/6] Running Ridge1e3 full family & incremental ablation (H=12)...", flush=True)
for sn, cols in SETS.items():
    pr, _ = run_wf(cols, 12, MODELS["Ridge1e3"])
    rows.append(eval_preds("Ridge1e3", sn, 12, pr, cols))
    preds_store[f"Ridge1e3__{sn}__H12"] = pr

# Recency-decay Ridge test (checks Chall3 open_08 decay!)
for sn in ("ONLY_PRICE_LIVE", "PL_NEWS_KEY", "PL_NK_KNN", "PL_NK_KNN_SS", "PL_NK_KNN_SS_ENT"):
    for hl in (2500, 5000):  # ~208d and ~416d half-life!
        pr, _ = run_wf(SETS[sn], 12, MODELS["Ridge1e3"], decay_hl=hl)
        rows.append(eval_preds(f"RidgeD{hl}", sn, 12, pr, SETS[sn]))
        preds_store[f"RidgeD{hl}__{sn}__H12"] = pr

# ==============================================================================
# 3. ORTHOGONALITY AUDIT AGAINST BASE PRICE_LIVE (strict residual IC!)
# ==============================================================================
print("\n[3/6] Computing orthogonality map (residual IC vs Ridge ONLY_PRICE_LIVE)...", flush=True)
base_p = preds_store["Ridge1e3__ONLY_PRICE_LIVE__H12"]
n_dev = SEAL - starts[0]
res_d = y_dev_12 - base_p[:n_dev]
res_s = y_seal_12[ok_s] - base_p[n_dev:][ok_s]
X_pl = F[PRICE_LIVE].to_numpy(float)[starts[0]:SEAL]
X_pln = (X_pl - X_pl.mean(axis=0)) / np.maximum(X_pl.std(axis=0), 1e-12)

orth_rows = []
for c in F.columns:
    if c in PRICE_LIVE: continue
    xd = F[c].to_numpy(float)[starts[0]:SEAL]
    xs = F[c].to_numpy(float)[SEAL:][ok_s]
    if xd.std() < 1e-12: continue
    xd_n = (xd - xd.mean()) / xd.std()
    mc = float(np.max(np.abs((xd_n[:, None] * X_pln).mean(axis=0))))
    ric_d = float(np.corrcoef(xd, res_d)[0, 1])
    ric_s = float(np.corrcoef(xs, res_s)[0, 1]) if xs.std() > 1e-12 else 0.0
    rt_d = ric_d * np.sqrt(len(res_d) / 12.0)
    orth_rows.append(dict(
        family=fmeta[c]["family"], feature=c, live_safe=fmeta[c]["live_safe"],
        ic12_dev=float(np.corrcoef(xd, y_dev_12)[0, 1]),
        ic12_seal=float(np.corrcoef(xs, y_seal_12[ok_s])[0, 1]) if xs.std() > 1e-12 else 0.0,
        res_ic_dev=ric_d, res_t_dev=rt_d, res_ic_seal=ric_s,
        max_corr_price=mc, same_sign_res=bool(ric_d * ric_s > 0),
    ))
orth_df = pd.DataFrame(orth_rows)
orth_df.to_csv(OUT / "chall3_orthogonality.csv", index=False)

# ==============================================================================
# 4. MULTI-HORIZON SCAN (H = 3, 6, 12, 24, 48) + MULTI-H BLEND!
# ==============================================================================
print("\n[4/6] Multi-horizon scan (H=3, 6, 12, 24, 48) & 6 other architectures...", flush=True)
mh_sets = ["ONLY_PRICE_LIVE", "PL_NEWS_KEY", "PL_NK_KNN", "PL_NK_KNN_SS", "PL_NK_KNN_SS_ENT"]
for H in (3, 6, 24, 48):
    for sn in mh_sets:
        pr, _ = run_wf(SETS[sn], H, MODELS["Ridge1e3"])
        rows.append(eval_preds("Ridge1e3", sn, H, pr, SETS[sn]))
        preds_store[f"Ridge1e3__{sn}__H{H}"] = pr

# Multi-horizon blend (equal z-blend of H=6, 12, 24!)
for sn in ("PL_NEWS_KEY", "PL_NK_KNN", "PL_NK_KNN_SS_ENT"):
    zs = []
    for H in (6, 12, 24):
        p = preds_store[f"Ridge1e3__{sn}__H{H}"]
        zs.append(p / (float(np.std(p[:n_dev])) + 1e-12))
    pmh = np.mean(zs, axis=0)
    rows.append(eval_preds("Ridge_MH_6_12_24", sn, 12, pmh, SETS[sn]))
    preds_store[f"RidgeMH__{sn}"] = pmh

# Other 6 architectures across core sets (H=12)
arch_sets = ["ONLY_PRICE_LIVE", "PL_NEWS_KEY", "PL_NEWS_TF", "PL_KNN", "PL_NK_KNN", "PL_NK_KNN_SS", "PL_NK_KNN_SS_ENT", "PL_NK_KNN_OHLC"]
for mname in ("Ridge3e3", "ENet", "LGBM", "XGB", "ET4", "MLP16"):
    for sn in arch_sets:
        pr, _ = run_wf(SETS[sn], 12, MODELS[mname])
        rows.append(eval_preds(mname, sn, 12, pr, SETS[sn]))
        preds_store[f"{mname}__{sn}__H12"] = pr

# Standalone zero-ML RAW_KNN signals!
for kcol in ("knn_pv_mean_k80", "knn_pv_mean_k160", "knn_pv_med_k160", "knn_pv_hit_k160", "knn_pv_sr_k160",
             "knn_pv_y6_k160", "knn_pv_y24_k160", "knn_pv_y48_k160", "knn_pv_rbf",
             "knn_np_mean_k160", "knn_st_cos_mean_k160", "knn_st_maha_rbf",
             "knn_shape12_cos_y12_k160", "knn_pv_over_vol_rv80", "knn_blend_pv_np_160", "knn_blend_all3_160"):
    pr = F[kcol].to_numpy(float)[starts[0]:]
    rows.append(eval_preds("RAW_KNN", kcol, 12, pr, [kcol]))

# Simple interpretable rules (for baseline comparison!)
def eval_rule(name: str, sig: np.ndarray, cols_used: list[str], th_val: float = 1.0, hyst_val: float = 0.0):
    pd_d, pd_s = sig[starts[0]:SEAL], sig[SEAL:]
    td = to_pos(pd_d, th_val, hyst_val)
    ts = to_pos(pd_s, th_val, hyst_val)
    rd = PaperExchange(2.5).run(opens[starts[0]:SEAL], closes[starts[0]:SEAL], td)
    rs = PaperExchange(2.5).run(opens[SEAL:], closes[SEAL:], ts)
    rs2 = PaperExchange(5.0).run(opens[SEAL:], closes[SEAL:], ts)
    rsl = PaperExchange(2.5).run(opens[SEAL:], closes[SEAL:], to_pos(pd_s, th_val, hyst_val, lag=1))
    ra = PaperExchange(2.5).run(opens[starts[0]:], closes[starts[0]:], np.r_[td, ts])
    _, dd_s, q_s = q_score(rs.equity)
    t_hac = float(ra.returns.mean() * np.sqrt(len(ra.returns) / hac_variance(ra.returns)))
    return dict(
        model="RULE", set=name, H=12, n_cols=len(cols_used), live_safe=set_is_live_safe(cols_used),
        ic12_dev=float(np.corrcoef(pd_d, y_dev_12)[0, 1]), ic12_seal=float(np.corrcoef(pd_s[ok_s], y_seal_12[ok_s])[0, 1]),
        ich_dev=np.nan, ich_seal=np.nan,
        dev_sr=float(sharpe(rd.returns)), pos_blks=np.nan, n_blks=len(starts) - 1, dev_tr=int(rd.trades),
        seal_sr=float(sharpe(rs.returns)), seal_2x=float(sharpe(rs2.returns)), seal_3x=np.nan,
        seal_l1=float(sharpe(rsl.returns)), seal_dd=dd_s, seal_q=q_s, seal_tr=int(rs.trades),
        seal_ret=float((rs.equity[-1] / 1e6 - 1) * 100), full_sr=float(sharpe(ra.returns)),
        full_dd=np.nan, full_q=np.nan, t_hac=t_hac, p_hac=float(norm.sf(t_hac)),
        dsr_10=float(uncertainty(ra.returns, 10, 0.015).get("dsr", np.nan)), dsr_50=np.nan,
        yearly={}, blks=[],
    )

rows.append(eval_rule("MR_40_raw", -F["z_sma_40d"].to_numpy(), ["z_sma_40d"], 1.0, 0.0))
rows.append(eval_rule("MR_40_lowvol", -F["z40_x_lowvol"].to_numpy(), ["z40_x_lowvol"], 1.0, 0.0))
rows.append(eval_rule("MOM_6_z", F["zmom_6"].to_numpy(), ["zmom_6"], 1.0, 0.2))
rows.append(eval_rule("MOM6_minus_Z40", F["mom6_minus_z40"].to_numpy(), ["mom6_minus_z40"], 1.5, 0.2))
rows.append(eval_rule("BUY_AND_HOLD", np.ones(N) * 2.0, [], 1.0, 0.0))

# Cross-architecture Ensembles (100% live-safe!)
def zpred(k: str) -> np.ndarray:
    p = preds_store[k]
    return p / (float(np.std(p[:n_dev])) + 1e-12)

for ename, keys in [
    ("ENS_LIN_NN", ["Ridge1e3__PL_NK_KNN_SS_ENT__H12", "ENet__PL_NK_KNN_SS_ENT__H12", "MLP16__PL_NK_KNN_SS_ENT__H12"]),
    ("ENS_6ARCH", [f"{m}__PL_NK_KNN_SS_ENT__H12" for m in ("Ridge1e3", "ENet", "LGBM", "XGB", "ET4", "MLP16")]),
    ("ENS_LIN_SS", ["Ridge1e3__PL_NK_KNN_SS__H12", "ENet__PL_NK_KNN_SS__H12"]),
    ("ENS_LIN_KNN", ["Ridge1e3__PL_NK_KNN__H12", "ENet__PL_NK_KNN__H12"]),
    ("ENS_BEST_MH_ALL", ["Ridge1e3__PL_NK_KNN_SS_ENT__H6", "Ridge1e3__PL_NK_KNN_SS_ENT__H12", "ENet__PL_NK_KNN_SS_ENT__H12", "Ridge1e3__PL_NK_KNN_SS_ENT__H24"]),
]:
    pe = np.mean([zpred(k) for k in keys], axis=0)
    rows.append(eval_preds(ename, "ENSEMBLE", 12, pe, SETS["PL_NK_KNN_SS_ENT"]))
    preds_store[ename] = pe

# 100% leak-free fold-internal orthogonal feature selection!
print("\n[5/6] Running leak-free fold-internal residual selector + 500-draw null test...", flush=True)
cand_cols = [c for c in F.columns if c not in PRICE_LIVE and fmeta[c]["live_safe"]]
Xb = F[PRICE_LIVE].to_numpy(float)
Xc = F[cand_cols].to_numpy(float)
for tk, al in ((20, 1000.0), (40, 2000.0)):
    pr_fo = np.zeros(N - starts[0])
    cnts = np.zeros(len(cand_cols), int)
    for s in starts:
        tr = np.zeros(N, bool); tr[2160:s - 12] = True; tr &= np.isfinite(y12)
        mb = make_pipeline(StandardScaler(), Ridge(alpha=1000.0)).fit(Xb[tr], y12[tr])
        rb = y12[tr] - mb.predict(Xb[tr])
        Xctr = Xc[tr]; sd = Xctr.std(axis=0); ok = sd > 1e-12
        rb_n = (rb - rb.mean()) / (rb.std() + 1e-12)
        corrs = np.zeros(len(cand_cols))
        corrs[ok] = np.abs(((Xctr[:, ok] - Xctr[:, ok].mean(axis=0)) / sd[ok] * rb_n[:, None]).mean(axis=0))
        top_ix = np.argsort(corrs)[::-1][:tk]
        cnts[top_ix] += 1
        m = make_pipeline(StandardScaler(), Ridge(alpha=al)).fit(np.hstack([Xb[tr], Xc[tr][:, top_ix]]), y12[tr])
        e = min(N, s + 2040)
        pr_fo[s - starts[0]:e - starts[0]] = m.predict(np.hstack([Xb[s:e], Xc[s:e][:, top_ix]]))
    rows.append(eval_preds(f"FoldOrtho_k{tk}", "PRICE_LIVE+FOLD_TOP", 12, pr_fo, PRICE_LIVE))
    preds_store[f"FoldOrtho_k{tk}"] = pr_fo
    if tk == 20:
        pd.DataFrame({"feature": cand_cols, "family": [fmeta[c]["family"] for c in cand_cols], "folds_selected": cnts}).sort_values("folds_selected", ascending=False).to_csv(OUT / "chall3_fold_selected.csv", index=False)

res_df = pd.DataFrame(rows).sort_values("full_sr", ascending=False)
res_df.to_csv(OUT / "chall3_ml_results.csv", index=False)
np.savez(OUT / "chall3_preds.npz", **preds_store)

# Pick champion live-safe model by DEV SR (honest: never pick by SEAL!)
live_ml = res_df[(res_df.live_safe) & (~res_df.model.isin(["RULE", "RAW_KNN"]))]
champ = live_ml.sort_values("dev_sr", ascending=False).iloc[0]
# Also compute coefs for Ridge1e3 PL_NK_KNN_SS_ENT!
pr_ch, cf_ch = run_wf(SETS["PL_NK_KNN_SS_ENT"], 12, MODELS["Ridge1e3"], get_coefs=True)
mc, sd_ = cf_ch.mean(axis=0), cf_ch.std(axis=0)
ord_c = np.argsort(np.abs(mc))[::-1][:20]
coef_rows = [dict(feature=SETS["PL_NK_KNN_SS_ENT"][i], family=fmeta[SETS["PL_NK_KNN_SS_ENT"][i]]["family"], mean_bp=round(float(mc[i]), 3), sd_bp=round(float(sd_[i]), 3)) for i in ord_c]
pd.DataFrame(coef_rows).to_csv(OUT / "chall3_top_drivers.csv", index=False)

# 500-draw circular-shift null test on TOP LIVE-SAFE DEV CHAMPION!
ch_key = None
for k in preds_store:
    if k.startswith(f"{champ.model}__{champ.set}__H{int(champ.H)}") or k == champ.model:
        ch_key = k; break
if ch_key is None:
    ch_key = "Ridge1e3__PL_NK_KNN_SS_ENT__H12"
p_ch = preds_store[ch_key]
th_ch = float(np.std(p_ch[:n_dev])) + 1e-12
ft_ch = np.r_[to_pos(p_ch[:n_dev], th_ch, 0.3), to_pos(p_ch[n_dev:], th_ch, 0.3)]
o_oof, c_oof = opens[starts[0]:], closes[starts[0]:]
real_sr = float(sharpe(PaperExchange(2.5).run(o_oof, c_oof, ft_ch).returns))
rng = np.random.default_rng(42)
null_srs = np.empty(500)
L = len(ft_ch)
for i in range(500):
    sh = int(rng.integers(240, L - 240))
    tsh = np.roll(ft_ch, sh); tsh[0] = 0
    null_srs[i] = float(sharpe(PaperExchange(2.5).run(o_oof, c_oof, tsh).returns))
p_perm = float((1 + np.sum(null_srs >= real_sr)) / 501)
np.save(OUT / "chall3_null_srs.npy", null_srs)

# Lot-sizing Q-score check on champion!
sizing_rows = []
for lots in (1, 2, 3, 5, 8):
    r_ = eval_preds(f"{champ.model}_lots{lots}", champ.set, int(champ.H), p_ch, SETS["PL_NK_KNN_SS_ENT"], lots=lots)
    sizing_rows.append(dict(lots=lots, dev_sr=round(r_["dev_sr"], 3), seal_sr=round(r_["seal_sr"], 3), seal_dd=round(r_["seal_dd"], 3), seal_q=round(r_["seal_q"], 3), seal_ret=round(r_["seal_ret"], 2), full_sr=round(r_["full_sr"], 3), full_q=round(r_["full_q"], 3)))
pd.DataFrame(sizing_rows).to_csv(OUT / "chall3_sizing_qscore.csv", index=False)

# Print clean summary tables
show = ["model", "set", "H", "n_cols", "live_safe", "ic12_dev", "ic12_seal", "dev_sr", "pos_blks", "seal_sr", "seal_2x", "seal_l1", "seal_dd", "seal_q", "seal_tr", "full_sr", "t_hac", "dsr_10"]
print("\n[6/6] === SUMMARY TABLES ===")
print("\n--- TOP 25 OVERALL BY FULL OOF SHARPE ---")
print(res_df[show].head(25).round(3).to_string(index=False))

print("\n--- STANDALONE FAMILIES (Ridge1e3, H=12) ---")
st_f = res_df[(res_df.model == "Ridge1e3") & (res_df.H == 12) & (res_df.set.str.startswith("ONLY_"))]
print(st_f[show].sort_values("full_sr", ascending=False).round(3).to_string(index=False))

print("\n--- INCREMENTAL ABLATION (Ridge1e3, H=12) ---")
in_f = res_df[(res_df.model == "Ridge1e3") & (res_df.H == 12) & (res_df.set.str.startswith("PL_") | (res_df.set == "ONLY_PRICE_LIVE") | (res_df.set == "ALL_FEATURES_DUMP"))]
print(in_f[show].sort_values("full_sr", ascending=False).round(3).to_string(index=False))

print("\n--- BEST PER ARCHITECTURE (H=12) ---")
ba = res_df[res_df.H == 12].groupby("model", sort=False).head(1)
print(ba[show].round(3).to_string(index=False))

print("\n--- MULTI-HORIZON CHECK (Ridge1e3 PL_NK_KNN_SS_ENT) ---")
mh = res_df[(res_df.model.str.startswith("Ridge")) & (res_df.set == "PL_NK_KNN_SS_ENT")]
print(mh[["model", "H", "ich_dev", "ich_seal", "dev_sr", "seal_sr", "seal_2x", "seal_l1", "seal_dd", "seal_q", "full_sr", "t_hac", "dsr_10"]].sort_values("H").round(3).to_string(index=False))

print("\n--- TOP 15 ORTHOGONAL FEATURES (RESIDUAL IC vs Ridge ONLY_PRICE_LIVE, same sign DEV & SEAL) ---")
go = orth_df[orth_df.same_sign_res].copy(); go["abs_rt"] = go.res_t_dev.abs()
print(go.sort_values("abs_rt", ascending=False).head(15)[["family", "live_safe", "feature", "ic12_dev", "ic12_seal", "res_ic_dev", "res_t_dev", "res_ic_seal", "max_corr_price"]].round(4).to_string(index=False))

print("\n--- TOP 15 FOLD-INTERNAL SELECTED FEATURES (max 7 folds) ---")
print(pd.read_csv(OUT / "chall3_fold_selected.csv").head(15).to_string(index=False))

print("\n--- TOP 15 DRIVERS: Ridge1e3 PL_NK_KNN_SS_ENT (bp per 1sd) ---")
print(pd.DataFrame(coef_rows).head(15).to_string(index=False))

print(f"\n--- NULL TEST (500 shifts, seed=42) on {ch_key} ---")
print(f"  real={real_sr:.3f}  null_mean={null_srs.mean():.3f}  null_max={null_srs.max():.3f}  p_perm={p_perm:.4f}")
print("\n--- SIZING Q-SCORE ---")
print(pd.DataFrame(sizing_rows).to_string(index=False))

summary = dict(
    champion_key=ch_key, champion_model=str(champ.model), champion_set=str(champ.set), champion_H=int(champ.H),
    champion_dev_sr=float(champ.dev_sr), champion_seal_sr=float(champ.seal_sr), champion_full_sr=float(champ.full_sr),
    champion_seal_q=float(champ.seal_q), champion_seal_dd=float(champ.seal_dd), champion_t_hac=float(champ.t_hac),
    champion_dsr_10=float(champ.dsr_10), champion_yearly=champ.yearly, champion_blks=champ.blks,
    null_real_sr=real_sr, null_mean=float(null_srs.mean()), null_max=float(null_srs.max()), null_p_perm=p_perm,
    elapsed_s=round(time.time() - t0, 1),
)
(OUT / "chall3_summary.json").write_text(json.dumps(summary, indent=2))
print(f"\nDONE CHALL3 TOURNAMENT IN {time.time() - t0:.1f}s!")
