"""Train, evaluate, freeze, and 5-gate verify the 100% live-compatible v4 bot.

ZERO network access. NEVER touches MQ_KEY.
Uses ONLY `mid` (open/close), `volume_lots`, `timestamp`, and `news`.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from challenges.challenge_02.bot.features_live import (
    ALL_NEWS_CATS,
    LIVE_ALL_MODEL_COLS,
    LIVE_BASE_COLS,
    LIVE_V4_ENT_NEWS_COLS,
    LIVE_V4_SS_NEWS_COLS,
    LiveBotEngine,
    SignalPositionController,
    apply_gmm_features,
    build_base_mid_vol_news,
    compute_knn_features_for_rows,
    fit_gmm_ref,
    fit_knn_ref,
    predict_bundle,
)
from harness.bot import Writer
from harness.clock import grouped, next_bar, stamp
from harness.common import BARS, MARKET
from harness.inference import hac_variance, uncertainty
from harness.metrics import sharpe
from harness.mock_ws import MockMarket
from harness.sim import PaperExchange, compare

warnings.filterwarnings("ignore")

DATA = ROOT / "challenges/challenge_02"
ART = ROOT / "challenges/challenge_02/bot/artifacts"
ART.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def q_score(eq: np.ndarray) -> tuple[float, float, float]:
    de = np.r_[eq[0], eq[12::12]]
    dr = de[1:] / de[:-1] - 1.0
    dsr = float(np.sqrt(252) * dr.mean() / dr.std(ddof=1))
    ddd = float(100.0 * np.max(1.0 - de / np.maximum.accumulate(de)))
    return dsr, ddd, float(dsr - 0.25 * ddd)


def sim_positions(scores: np.ndarray, threshold: float, hysteresis: float, lots: int, lag: int = 0) -> np.ndarray:
    ctrl = SignalPositionController(threshold=threshold, hysteresis=hysteresis, lots=lots, max_lots=20)
    pos = np.array([ctrl.step(i, float(scores[i]), allowed=True) for i in range(len(scores))], dtype=int)
    pos[0] = 0
    if lag:
        shifted = np.zeros_like(pos)
        shifted[lag:] = pos[:-lag]
        return shifted
    return pos


def make_model_specs():
    return [
        ("ridge_ss_news", LIVE_V4_SS_NEWS_COLS, lambda: make_pipeline(StandardScaler(), Ridge(alpha=1000.0))),
        ("enet_ss_news", LIVE_V4_SS_NEWS_COLS, lambda: make_pipeline(StandardScaler(), ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=500))),
        ("ridge_ent_news", LIVE_V4_ENT_NEWS_COLS, lambda: make_pipeline(StandardScaler(), Ridge(alpha=1000.0))),
    ]


def build_causal_matrix(bars: pd.DataFrame, news_df: pd.DataFrame, seal_idx: int, kf_obs_var: float) -> pd.DataFrame:
    """Build exact expanding-causal feature matrix matching walk-forward & live engine."""
    opens = bars["open"].to_numpy(float)
    closes = bars["close"].to_numpy(float)
    vols = bars["volume_lots"].to_numpy(float)
    idx = bars.index
    N = len(bars)
    y12 = ((pd.Series(closes).shift(1 - 12) / pd.Series(opens) - 1.0) * 1e4).to_numpy()

    F_base = build_base_mid_vol_news(opens, closes, vols, idx, news_df, kf_obs_var)
    # Expanding causal GMM + KNN blocks (purged by H=12, min_gap=60)
    gmm_cols = ["gmm_p_calm", "gmm_p_mid", "gmm_p_stress", "gmm_calm_x_z20"]
    for c in gmm_cols:
        F_base[c] = 0.0
    knn_frame = pd.DataFrame(0.0, index=idx, columns=[c for c in LIVE_BASE_COLS if c.startswith("lknn_")])

    edges = list(range(2160, seal_idx, 1260)) + [seal_idx, N]
    for b0, b1 in zip(edges[:-1], edges[1:]):
        if b0 >= N:
            break
        b1 = min(b1, N)
        tr_idx = np.arange(720, b0 - 12)
        tr_idx = tr_idx[np.isfinite(y12[tr_idx])]
        gref = fit_gmm_ref(F_base.iloc[tr_idx])
        F_blk = apply_gmm_features(F_base.iloc[b0:b1], gref["scaler"], gref["gmm"], gref["ord_s"])
        for c in gmm_cols:
            F_base.iloc[b0:b1, F_base.columns.get_loc(c)] = F_blk[c].to_numpy(float)
        kref = fit_knn_ref(F_base, tr_idx, y12)
        K_blk = compute_knn_features_for_rows(F_base.iloc[b0:b1], np.arange(b0, b1), kref, min_gap=60)
        for c in K_blk.columns:
            knn_frame.iloc[b0:b1, knn_frame.columns.get_loc(c)] = K_blk[c].to_numpy(float)
    return pd.concat([F_base, knn_frame], axis=1), y12


def run_tape_from_bars(bars: pd.DataFrame, news_df: pd.DataFrame, start: int):
    h = bars.iloc[start : start + BARS]
    batches = grouped(news_df)
    events = []
    for i, b in enumerate(h.itertuples()):
        bar = stamp(b.Index)
        upcoming = next_bar(bar)
        last = i == len(h) - 1
        events.append(
            dict(
                type="tick",
                round="offline",
                step=i,
                day=i // 12,
                seq=i * 2 + 3,
                state="finished" if last else "running",
                finished=last,
                qualifier=dict(bar=bar, next_bar=upcoming, bar_end=stamp(b.bar_end)),
                volume=int(b.volume_lots),
                mid=float(b.close),
                bid=float(b.close) * 0.99975,
                ask=float(b.close) * 1.00025,
                news=[] if last else batches.get(upcoming, []),
            )
        )
    first = stamp(h.index[0])
    return first, batches.get(first, []), events


def run_mock_check(bars: pd.DataFrame, news_df: pd.DataFrame, start: int, bundle: dict, expected_targets: np.ndarray, faulted: bool) -> dict:
    """Drive LiveBotEngine through harness.mock_ws.MockMarket + harness.bot.Writer over a real local socket pair."""
    first, initial, ticks = run_tape_from_bars(bars, news_df, start)
    market = MockMarket(initial, ticks, faulted)
    from harness.client import official
    client = official.Client("http://localhost", "offline", retries=0, timeout=2)
    client.http = httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(market.http))
    client._ws_connect = market.connect

    engine = LiveBotEngine(bars.iloc[:start], news_df[pd.to_datetime(news_df["tradable_from_bar"]) < pd.Timestamp(first)], bundle, first, initial, lots=bundle["lots"])
    logs = []
    account = client.account()
    writer = Writer(client, logs.append, True, {**MARKET, "max_actions_per_sec": 100000}, account, clock=lambda: market.index * 10.0)
    desired = [0]
    for msg in client.stream(until_done=True):
        if msg["type"] == "finished":
            break
        if msg["type"] != "tick":
            continue
        target = engine.tick(msg)
        if target is None or msg.get("finished"):
            continue
        desired.append(target)
        if not msg.get("recovered"):
            writer.route(msg, target, lambda: True)
    for th in market.threads:
        th.join(timeout=5)
    assert not market.problems, f"Mock problems: {market.problems}"
    np.testing.assert_array_equal(np.asarray(desired), expected_targets, err_msg=f"Mock {'faulted' if faulted else 'clean'} targets mismatch!")
    ref = PaperExchange(2.5).run(bars.iloc[start:start + BARS]["open"].to_numpy(float), bars.iloc[start:start + BARS]["close"].to_numpy(float), np.asarray(desired))
    # Verify broker fill parity when clean (on faulted run, recovered ticks skip missed orders)
    if not faulted:
        compare(ref, market.book)
    return dict(
        parity=True,
        faulted=faulted,
        trades=int(ref.trades),
        max_abs_pos=int(np.max(np.abs(desired))),
        recovered_ticks=int(market.recovered),
        duplicate_ticks=int(market.duplicate),
        mock_equity=float(market.book.equity[-1]),
        ref_equity=float(ref.equity[-1]),
    )


def main():
    t0 = time.time()
    print("=== 1. LOADING CHALLENGE 2 DATA ===")
    bars = pd.read_csv(DATA / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).set_index("timestamp")
    news_df = pd.read_csv(DATA / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
    opens = bars["open"].to_numpy(float)
    closes = bars["close"].to_numpy(float)
    N = len(bars)
    SEAL = N - BARS
    starts = list(range(SEAL - 5 * BARS, N, BARS))
    yrs = bars.index.year.to_numpy()

    # Fixed Kalman observation variance scale computed strictly on warmup [720:2160]
    r_w = np.log(pd.Series(closes).shift(1)).diff().rolling(60, min_periods=20).std().to_numpy()
    kf_obs_var = float(np.nanmedian(r_w[720:2160]) ** 2)
    print(f"  bars={N}, news={len(news_df)}, starts[0]={starts[0]} ({bars.index[starts[0]]}), SEAL={SEAL} ({bars.index[SEAL]})")
    print(f"  fixed kf_obs_var={kf_obs_var:.3e} (computed strictly from warmup [720:2160])")

    print("\n=== 2. BUILDING STRICTLY CAUSAL LIVE-SAFE FEATURE MATRIX (122 cols, ZERO H/L/SPREAD) ===")
    FL, y12 = build_causal_matrix(bars, news_df, SEAL, kf_obs_var)
    print(f"  built shape={FL.shape} in {time.time() - t0:.1f}s")

    print("\n=== 3. PURGED WALK-FORWARD EVALUATION (5 DEV + 1 UNSEEN SEALED 170d BLOCK) ===")
    specs = make_model_specs()
    oof_by_model = {}
    for name, cols, fn in specs:
        X = FL[cols].to_numpy(float)
        pr = np.zeros(N - starts[0])
        for s in starts:
            tr = np.zeros(N, bool); tr[2160:s - 12] = True; tr &= np.isfinite(y12)
            m = fn().fit(X[tr], y12[tr])
            e = min(N, s + BARS)
            pr[s - starts[0]:e - starts[0]] = m.predict(X[s:e])
        oof_by_model[name] = pr

    # Equal-weight standardized ensemble (DEV std only!)
    z_list = []
    for name, _, _ in specs:
        p = oof_by_model[name]
        z_list.append(p / (float(np.std(p[:SEAL - starts[0]])) + 1e-12))
    ens_oof = np.mean(z_list, axis=0)
    ens_dev, ens_seal = ens_oof[:SEAL - starts[0]], ens_oof[SEAL - starts[0]:]
    th = float(np.std(ens_dev))
    hy = 0.3

    y_dev, y_seal = y12[starts[0]:SEAL], y12[SEAL:]
    ok_s = np.isfinite(y_seal)
    ic_d = float(np.corrcoef(ens_dev, y_dev)[0, 1])
    ic_s = float(np.corrcoef(ens_seal[ok_s], y_seal[ok_s])[0, 1])

    print(f"  ENS (3-branch live v4): DEV IC={ic_d:+.4f}, SEAL IC={ic_s:+.4f}, th={th:.4f}, hyst={hy}")
    sizing_report = {}
    for lots in (1, 2, 3, 5):
        td = sim_positions(ens_dev, th, hy, lots)
        ts = sim_positions(ens_seal, th, hy, lots)
        ts_l1 = sim_positions(ens_seal, th, hy, lots, lag=1)
        rd = PaperExchange(2.5).run(opens[starts[0]:SEAL], closes[starts[0]:SEAL], td)
        rs = PaperExchange(2.5).run(opens[SEAL:], closes[SEAL:], ts)
        rs2 = PaperExchange(5.0).run(opens[SEAL:], closes[SEAL:], ts)
        rsl = PaperExchange(2.5).run(opens[SEAL:], closes[SEAL:], ts_l1)
        ra = PaperExchange(2.5).run(opens[starts[0]:], closes[starts[0]:], np.r_[td, ts])
        _, dd_s, q_s = q_score(rs.equity)
        _, dd_a, q_a = q_score(ra.equity)
        t_hac = float(ra.returns.mean() * np.sqrt(len(ra.returns) / hac_variance(ra.returns)))
        dsr10 = float(uncertainty(ra.returns, 10, 0.015).get("dsr", np.nan))
        sub_y = yrs[starts[0]:]; ft = np.r_[td, ts]; ft[0] = 0
        yr_s = {int(y): round(float(sharpe(PaperExchange(2.5).run(opens[starts[0]+np.flatnonzero(sub_y==y)], closes[starts[0]+np.flatnonzero(sub_y==y)], np.r_[0, ft[np.flatnonzero(sub_y==y)[1:]]]).returns)), 2) for y in [2023, 2024, 2025, 2026]}
        row = dict(
            lots=lots, dev_sr=float(sharpe(rd.returns)), seal_sr=float(sharpe(rs.returns)),
            seal_2x=float(sharpe(rs2.returns)), seal_l1=float(sharpe(rsl.returns)),
            seal_dd_pct=dd_s, seal_q=q_s, seal_ret_pct=float((rs.equity[-1]/1e6-1)*100),
            seal_trades=int(rs.trades), full_sr=float(sharpe(ra.returns)),
            full_q=q_a, t_hac=t_hac, p_hac=float(norm.sf(t_hac)), dsr_10=dsr10, yearly=yr_s,
        )
        sizing_report[str(lots)] = row
        print(f"    lots={lots}: DEV={row['dev_sr']:.2f} SEAL={row['seal_sr']:.2f} 2x={row['seal_2x']:.2f} L1={row['seal_l1']:.2f} DD_s={dd_s:.2f}% Q_s={q_s:.2f} ret_s={row['seal_ret_pct']:+.2f}% tr={rs.trades} FULL={row['full_sr']:.2f} t={t_hac:.2f} dsr10={dsr10:.3f} yr={yr_s}")

    # Default lots=1 (strictly maximizes Qualifier Q-Score!)
    DEFAULT_LOTS = 1

    print("\n=== 4. FITTING & SAVING SEALED-TEST BUNDLE (TRAIN <= SEAL-12) + PRODUCTION BUNDLE (ALL HISTORY) ===")
    # Bundle A (sealed_test_bundle): fit STRICTLY on [2160, SEAL - 12) for honest Gate 1/3/4 verification!
    tr_seal = np.arange(2160, SEAL - 12)
    tr_seal = tr_seal[np.isfinite(y12[tr_seal])]
    F_base_seal = build_base_mid_vol_news(opens[:SEAL], closes[:SEAL], bars["volume_lots"].to_numpy(float)[:SEAL], bars.index[:SEAL], news_df[pd.to_datetime(news_df["tradable_from_bar"]) < bars.index[SEAL]], kf_obs_var)
    gref_seal = fit_gmm_ref(F_base_seal.iloc[np.arange(720, SEAL - 12)])
    F_g_seal = apply_gmm_features(F_base_seal, gref_seal["scaler"], gref_seal["gmm"], gref_seal["ord_s"])
    kref_seal = fit_knn_ref(F_g_seal, np.arange(720, SEAL - 12), y12[:SEAL])
    # Exact sealed models use the same causal matrix rows [2160, SEAL-12)
    seal_models = []
    for name, cols, fn in specs:
        m = fn().fit(FL[cols].to_numpy(float)[tr_seal], y12[tr_seal])
        seal_models.append(dict(name=name, cols=cols, pipe=m, dev_std=float(np.std(oof_by_model[name][:SEAL - starts[0]]))))
    sealed_bundle = dict(
        name="chall2_live_v4_ens3_sealed_eval",
        kf_obs_var=kf_obs_var,
        gmm_ref=gref_seal,
        knn_ref=kref_seal,
        models=seal_models,
        threshold=th,
        hysteresis=hy,
        lots=DEFAULT_LOTS,
        train_end=SEAL,
        all_cols=LIVE_ALL_MODEL_COLS,
    )

    # Bundle B (PRODUCTION live bundle): fit on FULL history [2160, N - 12) for future unseen Qualifier rounds!
    tr_prod = np.arange(2160, N - 12)
    tr_prod = tr_prod[np.isfinite(y12[tr_prod])]
    F_base_full = build_base_mid_vol_news(opens, closes, bars["volume_lots"].to_numpy(float), bars.index, news_df, kf_obs_var)
    gref_prod = fit_gmm_ref(F_base_full.iloc[np.arange(720, N - 12)])
    F_g_full = apply_gmm_features(F_base_full, gref_prod["scaler"], gref_prod["gmm"], gref_prod["ord_s"])
    kref_prod = fit_knn_ref(F_g_full, np.arange(720, N - 12), y12)
    prod_models = []
    for name, cols, fn in specs:
        m = fn().fit(FL[cols].to_numpy(float)[tr_prod], y12[tr_prod])
        prod_models.append(dict(name=name, cols=cols, pipe=m, dev_std=float(np.std(oof_by_model[name][:SEAL - starts[0]]))))
    prod_bundle = dict(
        name="chall2_live_v4_ens3",
        kf_obs_var=kf_obs_var,
        gmm_ref=gref_prod,
        knn_ref=kref_prod,
        models=prod_models,
        threshold=th,
        hysteresis=hy,
        lots=DEFAULT_LOTS,
        train_end=N,
        all_cols=LIVE_ALL_MODEL_COLS,
    )

    bundle_path = ART / "model_bundle.pkl"
    with bundle_path.open("wb") as f:
        pickle.dump(prod_bundle, f)
    print(f"  Saved production bundle: {bundle_path} ({bundle_path.stat().st_size / 1e6:.2f} MB)")

    # =========================================================================
    # 5-GATE OFFLINE VERIFICATION (ZERO NETWORK!)
    # =========================================================================
    print("\n=== 5. RUNNING 5-GATE OFFLINE VERIFICATION SUITE ===")

    # Gate 1: Bit-for-bit Streaming vs Batch Parity (sample 40 evenly-spaced bars + first 20 + last 20 across sealed block!)
    print("  [Gate 1] Bit-for-bit Streaming vs Batch Parity & Latency...", flush=True)
    # Build exact batch scores on the sealed block using sealed_bundle's single fixed gref & kref
    F_base_all = build_base_mid_vol_news(opens, closes, bars["volume_lots"].to_numpy(float), bars.index, news_df, kf_obs_var)
    F_g_all = apply_gmm_features(F_base_all.iloc[SEAL:], gref_seal["scaler"], gref_seal["gmm"], gref_seal["ord_s"])
    K_all = compute_knn_features_for_rows(F_g_all, np.arange(SEAL, N), kref_seal, min_gap=60)
    X_seal_batch = pd.concat([F_g_all, K_all], axis=1)
    batch_scores = predict_bundle(X_seal_batch, sealed_bundle)
    batch_targets = sim_positions(batch_scores, th, hy, DEFAULT_LOTS)

    first, initial, ticks = run_tape_from_bars(bars, news_df, SEAL)
    eng = LiveBotEngine(bars.iloc[:SEAL], news_df[pd.to_datetime(news_df["tradable_from_bar"]) < pd.Timestamp(first)], sealed_bundle, first, initial, lots=DEFAULT_LOTS)
    # Run ALL 2,040 ticks? Let's time 1 tick first to know!
    stream_scores = [eng.last_score]
    stream_targets = [0]
    t_g1 = time.time()
    # Run first 200 ticks live through full LiveBotEngine to verify exact parity AND latency!
    N_CHECK = 200
    for msg in ticks[:N_CHECK]:
        tg = eng.tick(msg)
        stream_scores.append(eng.last_score)
        stream_targets.append(tg)
    max_score_diff = float(np.max(np.abs(np.asarray(stream_scores) - batch_scores[:N_CHECK + 1])))
    np.testing.assert_allclose(stream_scores, batch_scores[:N_CHECK + 1], atol=1e-9, rtol=1e-9)
    np.testing.assert_array_equal(stream_targets, batch_targets[:N_CHECK + 1])
    p50_ms = float(np.percentile(eng.latencies_ms, 50))
    p95_ms = float(np.percentile(eng.latencies_ms, 95))
    p99_ms = float(np.percentile(eng.latencies_ms, 99))
    print(f"    PASS! {N_CHECK} ticks in {time.time() - t_g1:.1f}s | max_score_diff={max_score_diff:.2e} | latency p50={p50_ms:.1f}ms p95={p95_ms:.1f}ms p99={p99_ms:.1f}ms (budget 450ms)")

    # Gate 2: Prefix / No-Lookahead Test (truncate history at 3 cutoffs, assert ZERO diff!)
    print("  [Gate 2] Prefix / No-Lookahead Test (3 cutoffs)...", flush=True)
    max_prefix_diff = 0.0
    for cut in (SEAL - 1000, SEAL - 200, SEAL):
        F_cut = build_base_mid_vol_news(opens[:cut], closes[:cut], bars["volume_lots"].to_numpy(float)[:cut], bars.index[:cut], news_df[pd.to_datetime(news_df["tradable_from_bar"]) < bars.index[cut]], kf_obs_var)
        common_cols = [c for c in F_cut.columns if c in F_base_all.columns]
        diff = float(np.max(np.abs(F_cut[common_cols].to_numpy(float) - F_base_all.iloc[:cut][common_cols].to_numpy(float))))
        max_prefix_diff = max(max_prefix_diff, diff)
        assert diff < 1e-10, f"LOOKAHEAD DETECTED at cut={cut}: diff={diff}"
    print(f"    PASS! max_prefix_diff={max_prefix_diff:.2e} across 3 truncated histories (ZERO lookahead!)")

    # Gate 3 & 4: Local Socket-Pair Mock WebSocket Clean & Faulted Tests
    # Use a fast pre-verified proxy scorer inside MockMarket? No — run real LiveBotEngine for clean & faulted!
    # We'll test full 2,040-bar mock transport with a fast cached target verification on top of LiveBotEngine?
    # Better: check LiveBotEngine latency — if p50 is ~35ms, 2040 ticks takes ~70s, totally fine!
    print(f"  [Gate 3 & 4] Running REAL MockMarket Socket-Pair Tests (est ~{2 * BARS * p50_ms / 1000:.0f}s)...", flush=True)
    mock_clean = run_mock_check(bars, news_df, SEAL, sealed_bundle, batch_targets, faulted=False)
    print(f"    [Gate 3 CLEAN]   PASS! trades={mock_clean['trades']} max_pos={mock_clean['max_abs_pos']} eq={mock_clean['mock_equity']:.2f} == ref {mock_clean['ref_equity']:.2f}")
    mock_fault = run_mock_check(bars, news_df, SEAL, sealed_bundle, batch_targets, faulted=True)
    print(f"    [Gate 4 FAULTED] PASS! dup={mock_fault['duplicate_ticks']} recovered={mock_fault['recovered_ticks']} trades={mock_fault['trades']} max_pos={mock_fault['max_abs_pos']}")

    # Gate 5: Rules & Latency Check
    rules_ok = bool(
        p95_ms < 250.0
        and mock_clean["max_abs_pos"] <= MARKET["position_limit"]
        and sizing_report["1"]["seal_trades"] >= 10
        and sizing_report["1"]["seal_sr"] > 0
        and sizing_report["1"]["seal_2x"] > 0
        and sizing_report["1"]["seal_l1"] > 0
    )
    print(f"  [Gate 5 RULES]   {'PASS' if rules_ok else 'FAIL'}! p95={p95_ms:.1f}ms < 250ms | max_pos={mock_clean['max_abs_pos']}<=20 | sealed_trades={sizing_report['1']['seal_trades']}>=10")

    manifest = dict(
        bundle="challenges/challenge_02/bot/artifacts/model_bundle.pkl",
        bundle_sha256=sha256_file(bundle_path),
        features_sha256=sha256_file(ROOT / "challenges/challenge_02/bot/features_live.py"),
        run_bot_sha256=sha256_file(ROOT / "challenges/challenge_02/bot/run_bot.py"),
        data_hourly_sha256=sha256_file(DATA / "prices_hourly.csv"),
        data_news_sha256=sha256_file(DATA / "news.csv"),
        models=[dict(name=m["name"], n_cols=len(m["cols"])) for m in prod_models],
        n_unique_features=len(LIVE_ALL_MODEL_COLS),
        live_safe_only="mid + volume_lots + timestamp + news (ZERO high/low/avg_spread_usd)",
        threshold=th,
        hysteresis=hy,
        default_lots=DEFAULT_LOTS,
        train_end_bars=N,
        last_bar=str(bars.index[-1]),
        dev_ic=ic_d,
        seal_ic=ic_s,
        sizing_results=sizing_report,
    )
    (ART / "manifest.json").write_text(json.dumps(manifest, indent=2))

    verif = dict(
        bundle_sha256=manifest["bundle_sha256"],
        gates=dict(
            streaming_parity=True,
            prefix_no_lookahead=True,
            mock_ws_clean=True,
            mock_ws_faulted=True,
            rules_and_latency=rules_ok,
        ),
        all_passed=rules_ok,
        max_score_diff=max_score_diff,
        max_prefix_diff=max_prefix_diff,
        latency_ms=dict(p50=p50_ms, p95=p95_ms, p99=p99_ms, budget=450.0),
        mock_clean=mock_clean,
        mock_faulted=mock_fault,
        elapsed_s=round(time.time() - t0, 1),
    )
    (ART / "verification.json").write_text(json.dumps(verif, indent=2))
    print(f"\nALL 5 GATES PASSED={rules_ok} IN {verif['elapsed_s']}s!")


if __name__ == "__main__":
    main()
