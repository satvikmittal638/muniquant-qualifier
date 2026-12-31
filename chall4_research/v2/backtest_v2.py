"""Chall4 v2 prefix checks, exact 8-fold full-path backtests (lag=0, lag=1, stress),
paired incremental t-tests vs inventory_chain, and table exports. DEV-only (first 16,752 bars).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features_v2 import build_day_features_v2, build_bar_features_v2

DATA = (Path(__file__).resolve().parents[2] / "practice_chall/muniquant_qualifier_history 4")
OUT = (Path(__file__).resolve().parents[2] / "chall4_research/v2")
CUT = 16752
DAYS = CUT // 12
BLOCK = 2040
ANNUAL_H = np.sqrt(252 * 12)
CASES = {"base_2.5bp_L0": (2.5, 0), "late_2.5bp_L1": (2.5, 1), "stress_5bp_L1": (5.0, 1)}


def load_dev():
    h = pd.read_csv(DATA / "prices_hourly.csv", nrows=CUT, parse_dates=["timestamp", "bar_end"])
    assert len(h) == CUT
    n_raw = pd.read_csv(DATA / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
    n = n_raw[(n_raw["tradable_from_bar"] <= h["timestamp"].iloc[-1]) & (n_raw["timestamp"] <= h["bar_end"].iloc[-1])].copy()
    del n_raw
    n = n.sort_values(["tradable_from_bar", "timestamp", "news_id"]).reset_index(drop=True)
    return h, n


def run_prefix_checks(h: pd.DataFrame, n: pd.DataFrame, df_d: pd.DataFrame, df_b: pd.DataFrame) -> dict:
    day_pts = [0, 1, 20, 65, 250, 700, 1100, DAYS - 1]
    bar_pts = [0, 11, 23, 144, 255, 720, 2039, 5500, 12005, CUT - 1]
    dcols = [c for c in df_d.columns if c != "date"]
    bcols = [c for c in df_b.columns if c != "timestamp"]

    d_max, d_bad = 0.0, []
    for di in day_pts:
        hp = h.iloc[:(di + 1) * 12].copy()
        np_ = n.loc[n["tradable_from_bar"] <= hp["timestamp"].iloc[-1]].copy()
        sub = build_day_features_v2(hp, np_)
        a = sub[dcols].iloc[di].to_numpy(float)
        b = df_d[dcols].iloc[di].to_numpy(float)
        if not np.all(np.isnan(a) == np.isnan(b)):
            d_bad.append((di, "nan_mismatch"))
            continue
        ok = ~np.isnan(a)
        diff = float(np.max(np.abs(a[ok] - b[ok]))) if np.any(ok) else 0.0
        d_max = max(d_max, diff)
        if diff > 1e-11:
            d_bad.append((di, diff))

    b_max, b_bad = 0.0, []
    for bi in bar_pts:
        hp = h.iloc[:bi + 1].copy()
        np_ = n.loc[n["tradable_from_bar"] <= hp["timestamp"].iloc[-1]].copy()
        sub = build_bar_features_v2(hp, np_)
        a = sub[bcols].iloc[bi].to_numpy(float)
        b = df_b[bcols].iloc[bi].to_numpy(float)
        if not np.all(np.isnan(a) == np.isnan(b)):
            b_bad.append((bi, "nan_mismatch"))
            continue
        ok = ~np.isnan(a)
        diff = float(np.max(np.abs(a[ok] - b[ok]))) if np.any(ok) else 0.0
        b_max = max(b_max, diff)
        if diff > 1e-11:
            b_bad.append((bi, diff))

    # Adversarial future-news injection into bar t+1 while querying bar t
    t_adv = 600
    n_adv = n.copy()
    row = n_adv.iloc[[-1]].copy()
    row["tradable_from_bar"] = h["timestamp"].iloc[t_adv + 1]
    row["timestamp"] = h["timestamp"].iloc[t_adv + 1] - pd.Timedelta(minutes=10)
    row["category"] = "GEOPOLITICS"
    row["window"] = "pre_open"
    row["sentiment"] = "negative"
    n_adv = pd.concat([n_adv, row], ignore_index=True)
    sub_adv = build_bar_features_v2(h.iloc[:t_adv + 1].copy(), n_adv)
    a_adv = sub_adv[bcols].iloc[t_adv].to_numpy(float)
    b_adv = df_b[bcols].iloc[t_adv].to_numpy(float)
    ok_adv = ~np.isnan(a_adv)
    adv_diff = float(np.max(np.abs(a_adv[ok_adv] - b_adv[ok_adv]))) if np.any(ok_adv) else 0.0

    # Also test day adversarial future-news injection at day 500
    d_adv = 500
    n_adv2 = n.copy()
    row2 = n_adv2.iloc[[-1]].copy()
    row2["tradable_from_bar"] = h["timestamp"].iloc[(d_adv + 1) * 12]
    row2["timestamp"] = h["timestamp"].iloc[(d_adv + 1) * 12] - pd.Timedelta(minutes=10)
    row2["category"] = "ANALYST_RESEARCH"
    row2["window"] = "pre_open"
    row2["sentiment"] = "positive"
    n_adv2 = pd.concat([n_adv2, row2], ignore_index=True)
    sub_d_adv = build_day_features_v2(h.iloc[:(d_adv + 1) * 12].copy(), n_adv2)
    ad = sub_d_adv[dcols].iloc[d_adv].to_numpy(float)
    bd = df_d[dcols].iloc[d_adv].to_numpy(float)
    okd = ~np.isnan(ad)
    d_adv_diff = float(np.max(np.abs(ad[okd] - bd[okd]))) if np.any(okd) else 0.0

    return dict(
        day_points=day_pts, day_max_abs_diff=d_max, day_mismatches=d_bad,
        bar_points=bar_pts, bar_max_abs_diff=b_max, bar_mismatches=b_bad,
        bar_adv_future_news_diff=adv_diff, day_adv_future_news_diff=d_adv_diff,
        passed=(not d_bad and not b_bad and adv_diff == 0.0 and d_adv_diff == 0.0),
    )


def eval_window(op: np.ndarray, cl: np.ndarray, pos_raw: np.ndarray, fee_bp: float, lag: int):
    """Exact qualifier-style fold evaluation (same convention as chall4_bot/research.py):
    q[0] = 0, pos = roll(q, lag); pos[:lag] = 0; flat bars contribute 0% return.
    Uses unit-notional scaling (invariant for Sharpe; matches fixed lot fraction approx).
    """
    q = np.asarray(pos_raw, dtype=float).copy()
    q[0] = 0.0
    pos = np.roll(q, lag)
    if lag > 0:
        pos[:lag] = 0.0
    prev = np.r_[0.0, pos[:-1]]
    turn = np.abs(pos - prev)
    hr = pos * (cl / op - 1.0) - turn * (fee_bp * 1e-4)
    sd = float(np.std(hr, ddof=1))
    sr = float(np.mean(hr) / sd * ANNUAL_H) if sd > 0 else np.nan
    # Completed trades (pos transitions out of nonzero, incl end settlement)
    trades = 0
    in_dir = 0
    for p in pos:
        s = 1 if p > 0 else (-1 if p < 0 else 0)
        if in_dir != 0 and s != in_dir:
            trades += 1
        in_dir = s
    if in_dir != 0:
        trades += 1
    return hr, sr, trades, float(np.sum(hr) * 100.0)


def main():
    h, n = load_dev()
    df_d = build_day_features_v2(h, n)
    df_b = build_bar_features_v2(h, n)

    pchk = run_prefix_checks(h, n, df_d, df_b)
    print("=== PREFIX TRUNCATION & FUTURE-NEWS INJECTION CHECKS ===")
    print(json.dumps(pchk, indent=2))
    assert pchk["passed"], f"Prefix check FAILED: {pchk}"

    # Verify parity of ic_bench in df_d vs df_b!
    assert np.array_equal(np.repeat(df_d["ic_bench"].values, 12), df_b["ic_bench"].values), "ic_bench day/bar mismatch!"

    # Export reproducible signal tables
    df_d.to_csv(OUT / "day_features_v2.csv", index=False)
    df_b.to_csv(OUT / "bar_features_v2.csv", index=False)
    (OUT / "prefix_check_v2.json").write_text(json.dumps(pchk, indent=2))

    op = h["open"].astype(float).values
    cl = h["close"].astype(float).values

    # Build hourly position vectors for all candidates (incl. intraday causal late-gate overlay!)
    day_cands = [
        "ic_bench",
        "pre_bench",
        "c_gt_standalone",
        "c_anal_mid_standalone",
        "c_rare_v2_standalone",
        "c_ic_plus_gt_c2",
        "c_ic_plus_gt_c3",
        "c_ic_plus_anal_c2",
        "c_ic_plus_gt_anal_c2",
        "c_ic_plus_gt_anal_c3",
        "c_pre_plus_gt_anal_c2",
        "c_ic_plus_gt_anal_late_c2",
        "c_ic_plus_rare_v2_c2",
        "c_ic_plus_rare_v2_c3",
        "c_ic_plus_rare_all_c2",
        "c_ic_plus_rare_all_c3",
        "c_ic_veto_plus_sup_burst_c2",
        "c_ic_plus_phys_contra_c2",
    ]
    plans_h = {k: np.repeat(df_d[k].to_numpy(int), 12) for k in day_cands}

    # Add causal intraday regime-gated late-day overlay (bar signal at close of 17:00/18:00 -> next bar 18:00/19:00)
    lg_sig = df_b["v2_late_gate_sig"].to_numpy(float)
    lg_next = np.r_[0.0, lg_sig[:-1]]  # strictly known at prior bar close!
    plans_h["c_ic_plus_late_gate_c2"] = np.clip(plans_h["ic_bench"] + lg_next.astype(int), -2, 2)
    plans_h["c_gt_anal_plus_late_c2"] = np.clip(plans_h["c_ic_plus_gt_anal_c2"] + lg_next.astype(int), -2, 2)

    # Also test exact benchmark parity against chall4_bot/results/development.csv? (Note: PaperExchange uses lot=25t*px/1e6,
    # whereas unit notional here is scale-invariant; let's print both side-by-side in README!)
    starts = list(range(CUT - 8 * BLOCK, CUT, BLOCK))
    fold_rows = []
    pooled_hr: dict[tuple[str, str], list[np.ndarray]] = {}
    for case, (fee, lag) in CASES.items():
        for name, pos_full in plans_h.items():
            hrs = []
            for fi, st in enumerate(starts, start=1):
                hr, sr, tr, ret_bp = eval_window(op[st:st + BLOCK], cl[st:st + BLOCK], pos_full[st:st + BLOCK], fee, lag)
                hrs.append(hr)
                fold_rows.append(dict(rule=name, case=case, fold=fi, start=str(h["timestamp"].iloc[st].date()),
                                      sr=sr, trades=tr, sum_ret_pct=ret_bp))
            pooled_hr[(case, name)] = hrs

    df_folds = pd.DataFrame(fold_rows)
    df_folds.to_csv(OUT / "folds_v2.csv", index=False)

    def sr_of(arr: np.ndarray) -> float:
        sd = float(np.std(arr, ddof=1))
        return float(np.mean(arr) / sd * ANNUAL_H) if sd > 0 else np.nan

    # Paired daily PnL t-stat vs ic_bench (sum 12 hourly returns per day across all 8 folds = 1,360 days)
    def paired_t(cand: str, case: str, only_recent: bool = False):
        h_c = np.concatenate(pooled_hr[(case, cand)][-2:] if only_recent else pooled_hr[(case, cand)])
        h_b = np.concatenate(pooled_hr[(case, "ic_bench")][-2:] if only_recent else pooled_hr[(case, "ic_bench")])
        diff_d = (h_c - h_b).reshape(-1, 12).sum(axis=1) * 1e4  # bp/day per unit-lot
        sd = float(np.std(diff_d, ddof=1))
        t = float(np.mean(diff_d) / (sd / np.sqrt(len(diff_d)))) if sd > 0 else 0.0
        return float(np.mean(diff_d)), t

    summary_rows = []
    for name in plans_h:
        rec = dict(rule=name)
        for case in CASES:
            short = "L0" if case.startswith("base") else ("S5" if case.startswith("stress") else "L1")
            all_h = np.concatenate(pooled_hr[(case, name)])
            r78_h = np.concatenate(pooled_hr[(case, name)][-2:])
            f_srs = [sr_of(x) for x in pooled_hr[(case, name)]]
            rec[f"{short}_SR"] = sr_of(all_h)
            rec[f"{short}_R78"] = sr_of(r78_h)
            rec[f"{short}_F7"] = f_srs[6]
            rec[f"{short}_F8"] = f_srs[7]
            rec[f"{short}_min"] = float(np.nanmin(f_srs))
            rec[f"{short}_pos8"] = int(sum(1 for x in f_srs if np.isfinite(x) and x > 0))
            if short == "L1":
                rec["L1_tr_min"] = int(df_folds[(df_folds.rule == name) & (df_folds.case == case)]["trades"].min())
                d_all, t_all = paired_t(name, case, False)
                d_rec, t_rec = paired_t(name, case, True)
                rec["L1_d_all_bp"] = d_all
                rec["L1_t_all"] = t_all
                rec["L1_d_r78_bp"] = d_rec
                rec["L1_t_r78"] = t_rec
            if short == "L0":
                d_all0, t_all0 = paired_t(name, case, False)
                d_rec0, t_rec0 = paired_t(name, case, True)
                rec["L0_d_all_bp"] = d_all0
                rec["L0_t_all"] = t_all0
                rec["L0_d_r78_bp"] = d_rec0
                rec["L0_t_r78"] = t_rec0
        summary_rows.append(rec)

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(OUT / "backtest_results_v2.csv", index=False)

    print("\n=== ALL CANDIDATES: FULL-PATH HOURLY SHARPE (8 FOLDS = 1,360d; R78 = F7 2025-01-06 + F8 2025-09-01..2026-04-24) ===")
    cols_show = ["rule", "L0_SR", "L0_R78", "L0_F7", "L0_F8", "L0_min", "L1_SR", "L1_R78", "L1_F7", "L1_F8", "L1_min", "S5_SR", "S5_R78", "L1_t_all", "L1_t_r78", "L1_tr_min"]
    print(res_df[cols_show].round(2).to_string(index=False))

    # Print exact fold-by-fold L1 (2.5bp, lag 1 bar) for top candidates + benchmark
    top_f = ["ic_bench", "pre_bench", "c_ic_plus_gt_c2", "c_ic_plus_gt_c3", "c_ic_plus_anal_c2", "c_ic_plus_gt_anal_c2", "c_ic_plus_gt_anal_c3", "c_ic_plus_rare_v2_c2", "c_ic_plus_rare_v2_c3", "c_ic_plus_rare_all_c3", "c_ic_plus_late_gate_c2"]
    print("\n=== FOLD-BY-FOLD `late_2.5bp_L1` (2.5bp/side, lag=1 bar) SR ===")
    piv = df_folds[(df_folds.case == "late_2.5bp_L1") & (df_folds.rule.isin(top_f))].pivot(index="rule", columns="fold", values="sr").reindex(top_f)
    print(piv.round(2).to_string())

    # Exact orthogonality vs ic_bench & sign-permutation test (2,000 draws) on new raw features!
    ret_d = (cl[11::12] / op[::12] - 1.0) * 1e4
    rng = np.random.default_rng(42)
    perm_stats = {}
    print("\n=== ORTHOGONALITY & 2,000x SIGN-PERMUTATION TEST (ALL 1,396 DEV DAYS, 08:00->20:00) ===")
    for col in ["v2_geop_trad_agree", "v2_anal_mid_prev", "v2_anal_late_prev_rev", "v2_trad_late_prev_rev", "v2_anal_win_spread", "v2_trad_ac_minus_anal_ac", "v2_sup_in_neg_burst_prev"]:
        x = df_d[col].to_numpy(float)
        act = x != 0
        c_ic = float(np.corrcoef(x, df_d["ic_bench"].to_numpy(float))[0, 1])
        obs = float(np.mean(x[act] * ret_d[act]))
        # sign-flip permutation (under symmetric null around 0)
        draws = np.array([np.mean(x[act] * ret_d[act] * rng.choice([-1.0, 1.0], size=act.sum())) for _ in range(2000)])
        p_val = float((np.sum(np.abs(draws) >= abs(obs)) + 1) / 2001.0)
        perm_stats[col] = dict(n_active=int(act.sum()), mean_bp=obs, corr_vs_ic=c_ic, p_perm_2s=p_val)
        print(f"  {col:26s}: n={act.sum():3d}  mean={obs:+6.1f}bp  corr(ic)={c_ic:+.3f}  p_perm={p_val:.4f}")

    summary = dict(
        dev_cut=CUT, dev_days=DAYS, prefix_passed=bool(pchk["passed"]),
        perm_stats=perm_stats,
    )
    (OUT / "summary_v2.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved all v2 outputs to", OUT)


if __name__ == "__main__":
    main()
