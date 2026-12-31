"""Evaluate Challenge 4 causal features (DEV-only, purged), run prefix tests, and export tables."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_day_features, build_bar_features

DATA_DIR = (Path(__file__).resolve().parents[1] / "practice_chall/muniquant_qualifier_history 4")
OUT_DIR = (Path(__file__).resolve().parents[1] / "chall4_research")
DEV_N = 16752
DEV_DAYS = 1396
COST_BP = 2.5  # per side (AI_BOT_GUIDE.md:83)
ANNUAL_H = np.sqrt(252 * 12)


def load_dev():
    h = pd.read_csv(DATA_DIR / "prices_hourly.csv", nrows=DEV_N, parse_dates=["timestamp", "bar_end"])
    assert len(h) == DEV_N
    last_ts, last_end = h["timestamp"].iloc[-1], h["bar_end"].iloc[-1]
    n_raw = pd.read_csv(DATA_DIR / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
    n = n_raw[(n_raw["tradable_from_bar"] <= last_ts) & (n_raw["timestamp"] <= last_end)].copy()
    del n_raw
    n = n.sort_values(["tradable_from_bar", "timestamp", "news_id"]).reset_index(drop=True)
    return h, n


def ic_stats(x: np.ndarray, y: np.ndarray, yrs: np.ndarray):
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv, yr = x[m], y[m], yrs[m]
    if len(xv) < 50 or np.std(xv) < 1e-12:
        return dict(n=int(len(xv)), ic=np.nan, t=np.nan, h1=np.nan, h2=np.nan, yrs_same=0, yrs_tot=0, yr_str="")
    ic = float(np.corrcoef(xv, yv)[0, 1])
    t = ic * np.sqrt((len(xv) - 2) / max(1.0 - ic * ic, 1e-9))
    mid = len(xv) // 2
    h1 = float(np.corrcoef(xv[:mid], yv[:mid])[0, 1]) if np.std(xv[:mid]) > 1e-12 else np.nan
    h2 = float(np.corrcoef(xv[mid:], yv[mid:])[0, 1]) if np.std(xv[mid:]) > 1e-12 else np.nan
    sgn = 1.0 if ic >= 0 else -1.0
    yc_parts = []
    same, tot = 0, 0
    for y_i in range(2021, 2027):
        ym = yr == y_i
        if ym.sum() >= 30 and np.std(xv[ym]) > 1e-12:
            cy = float(np.corrcoef(xv[ym], yv[ym])[0, 1])
            tot += 1
            if cy * sgn > 0:
                same += 1
            yc_parts.append(f"{y_i%100}:{cy:+.2f}")
    return dict(n=int(len(xv)), ic=ic, t=float(t), h1=h1, h2=h2, yrs_same=same, yrs_tot=tot, yr_str=" ".join(yc_parts))


def hourly_path_backtest(pos_target: np.ndarray, open_px: np.ndarray, close_px: np.ndarray, cost_bp: float = COST_BP):
    """Evaluate target position vector `pos_target[t]` held during bar `t` (open[t] -> close[t]).

    Position changes between `pos_target[t-1]` and `pos_target[t]` pay `cost_bp` per unit turnover
    at `open[t]` (== `close[t-1]`). Hours with pos == 0 contribute 0.0 to hourly returns
    (full-path Sharpe per AI_BOT_GUIDE.md:36-37, no DD penalty).
    Counts completed trades (0 -> nonzero -> 0, held >= 1 bar; reversal closes 1 & opens 1).
    """
    n_b = len(pos_target)
    pos = np.where(np.isfinite(pos_target), pos_target, 0.0).astype(float)
    bar_ret = close_px / open_px - 1.0
    prev_pos = np.r_[0.0, pos[:-1]]
    turnover = np.abs(pos - prev_pos)
    c = cost_bp * 1e-4
    # exact-ish simple return on notional=1 per unit |pos| (for pos in {-1, 0, +1})
    h_ret = pos * bar_ret - turnover * c
    sd = float(np.std(h_ret, ddof=1))
    sr = float(np.mean(h_ret) / sd * ANNUAL_H) if sd > 0 else 0.0
    tot_ret = float(np.prod(1.0 + h_ret) - 1.0) * 100.0
    # completed trades count
    trades = 0
    in_dir = 0
    for p in pos:
        s = 1 if p > 0 else (-1 if p < 0 else 0)
        if in_dir != 0 and s != in_dir:
            trades += 1
        in_dir = s
    if in_dir != 0:
        trades += 1  # end-of-session settlement closes last trade
    active_frac = float(np.mean(pos != 0))
    return dict(sr=sr, ret_pct=tot_ret, trades=trades, active_pct=active_frac * 100.0,
                turn_per_day=float(np.sum(turnover) / (n_b / 12.0)))


def prefix_checks(h: pd.DataFrame, n: pd.DataFrame, df_bar: pd.DataFrame, df_day: pd.DataFrame):
    bar_pts = [0, 11, 23, 144, 149, 500, 1234, 4999, 10005, DEV_N - 1]
    day_pts = [0, 1, 10, 50, 200, 600, 1000, DEV_DAYS - 1]
    num_cols_b = [c for c in df_bar.columns if c not in ("timestamp",)]
    num_cols_d = [c for c in df_day.columns if c not in ("date",)]

    bar_max_diff = 0.0
    bar_mismatches = []
    for t in bar_pts:
        hp = h.iloc[:t + 1].copy()
        np_ = n.loc[n["tradable_from_bar"] <= hp["timestamp"].iloc[-1]].copy()
        sub = build_bar_features(hp, np_)
        a = sub[num_cols_b].iloc[t].to_numpy(dtype=float)
        b = df_bar[num_cols_b].iloc[t].to_numpy(dtype=float)
        nan_eq = np.isnan(a) == np.isnan(b)
        if not np.all(nan_eq):
            bad = [num_cols_b[i] for i in np.flatnonzero(~nan_eq)]
            bar_mismatches.append((t, "nan_mismatch", bad))
            continue
        ok = ~np.isnan(a)
        diff = float(np.max(np.abs(a[ok] - b[ok]))) if np.any(ok) else 0.0
        bar_max_diff = max(bar_max_diff, diff)
        if diff > 1e-11:
            bad = [num_cols_b[i] for i in range(len(num_cols_b)) if ok[i] and abs(a[i] - b[i]) > 1e-11]
            bar_mismatches.append((t, diff, bad))

    # Also test adversarial future-news injection does NOT affect bar t!
    t_adv = 500
    n_adv = n.copy()
    future_row = n_adv.iloc[[-1]].copy()
    future_row["tradable_from_bar"] = h["timestamp"].iloc[t_adv + 1]
    future_row["timestamp"] = h["timestamp"].iloc[t_adv + 1] - pd.Timedelta(minutes=5)
    future_row["sentiment"] = "negative"
    future_row["category"] = "ENERGY_COSTS"
    future_row["window"] = "pre_open"
    n_adv = pd.concat([n_adv, future_row], ignore_index=True)
    sub_adv = build_bar_features(h.iloc[:t_adv + 1].copy(), n_adv)
    a_adv = sub_adv[num_cols_b].iloc[t_adv].to_numpy(dtype=float)
    b_adv = df_bar[num_cols_b].iloc[t_adv].to_numpy(dtype=float)
    ok_adv = ~np.isnan(a_adv)
    adv_diff = float(np.max(np.abs(a_adv[ok_adv] - b_adv[ok_adv]))) if np.any(ok_adv) else 0.0

    day_max_diff = 0.0
    day_mismatches = []
    for d_i in day_pts:
        hp = h.iloc[:(d_i + 1) * 12].copy()
        np_ = n.loc[n["tradable_from_bar"] <= hp["timestamp"].iloc[-1]].copy()
        sub = build_day_features(hp, np_)
        a = sub[num_cols_d].iloc[d_i].to_numpy(dtype=float)
        b = df_day[num_cols_d].iloc[d_i].to_numpy(dtype=float)
        nan_eq = np.isnan(a) == np.isnan(b)
        if not np.all(nan_eq):
            bad = [num_cols_d[i] for i in np.flatnonzero(~nan_eq)]
            day_mismatches.append((d_i, "nan_mismatch", bad))
            continue
        ok = ~np.isnan(a)
        diff = float(np.max(np.abs(a[ok] - b[ok]))) if np.any(ok) else 0.0
        day_max_diff = max(day_max_diff, diff)
        if diff > 1e-11:
            bad = [num_cols_d[i] for i in range(len(num_cols_d)) if ok[i] and abs(a[i] - b[i]) > 1e-11]
            day_mismatches.append((d_i, diff, bad))

    res = dict(
        bar_points_tested=bar_pts,
        bar_max_abs_diff=bar_max_diff,
        bar_mismatches=bar_mismatches,
        adversarial_future_news_diff=adv_diff,
        day_points_tested=day_pts,
        day_max_abs_diff=day_max_diff,
        day_mismatches=day_mismatches,
        passed=(len(bar_mismatches) == 0 and len(day_mismatches) == 0 and adv_diff == 0.0),
    )
    return res


def main():
    h, n = load_dev()
    df_day = build_day_features(h, n)
    df_bar = build_bar_features(h, n)

    pchk = prefix_checks(h, n, df_bar, df_day)
    print("=== PREFIX TRUNCATION CAUSALITY CHECK ===")
    print(json.dumps(pchk, indent=2))
    assert pchk["passed"], f"Prefix check FAILED: {pchk}"

    # Export reproducible feature tables
    df_day.to_csv(OUT_DIR / "day_features.csv", index=False)
    df_bar.to_csv(OUT_DIR / "bar_features.csv", index=False)
    (OUT_DIR / "prefix_check.json").write_text(json.dumps(pchk, indent=2))

    # Purged forward targets (strictly within DEV_N)
    open_px = h["open"].astype(float).values
    close_px = h["close"].astype(float).values
    yrs_d = df_day["date"].dt.year.values
    yrs_b = pd.to_datetime(df_bar["timestamp"]).dt.year.values

    # Day targets: enter at 08:00 open of day d, exit at 20:00 close of day d (or d+1)
    y_d0 = close_px[11::12] / open_px[0::12] - 1.0
    y_d01 = np.full(DEV_DAYS, np.nan)
    y_d01[:-1] = close_px[23::12] / open_px[0::12][:-1] - 1.0
    y_d1 = np.r_[y_d0[1:], np.nan]

    day_cols = [c for c in df_day.columns if c not in ("date", "day_idx")]
    day_rows = []
    for col in day_cols:
        x = df_day[col].to_numpy(dtype=float)
        st0 = ic_stats(x, y_d0, yrs_d)
        st01 = ic_stats(x, y_d01, yrs_d)
        st1 = ic_stats(x, y_d1, yrs_d)
        grp = col.split("_")[0]
        # Simple unoptimized directional Sharpe: hold sign(x) for day d (08:00..20:00), full hourly path!
        # Note: invert sign if full-sample IC < 0 ONLY for reference diagnostic? NO — keep fixed natural sign!
        # Show BOTH raw +1*sign(x) full-path Sharpe (zero fitting!) and sign-aligned note.
        pos_d = np.sign(np.nan_to_num(x, nan=0.0))
        pos_h = np.repeat(pos_d, 12)
        bt_raw = hourly_path_backtest(pos_h, open_px, close_px, COST_BP)
        day_rows.append(dict(
            feature=col, group=grp, ic_d0=st0["ic"], t_d0=st0["t"],
            h1_d0=st0["h1"], h2_d0=st0["h2"],
            yrs_same=f"{st0['yrs_same']}/{st0['yrs_tot']}", yr_ics=st0["yr_str"],
            ic_d01=st01["ic"], ic_d1=st1["ic"],
            raw_sr_d0=bt_raw["sr"], raw_ret_pct=bt_raw["ret_pct"],
            trades=bt_raw["trades"], active_pct=bt_raw["active_pct"],
        ))
    ev_day = pd.DataFrame(day_rows).sort_values("t_d0", key=lambda s: s.abs(), ascending=False)
    ev_day.to_csv(OUT_DIR / "feature_eval_day.csv", index=False)

    print("\n=== DAY FEATURES (08:00 open -> 20:00 close, purged DEV, sorted by |t_d0|) ===")
    for _, r in ev_day.head(30).iterrows():
        print(f"  {r['feature']:28s} [{r['group']:3s}] ic0={r['ic_d0']:+.3f} (t={r['t_d0']:+5.2f}) "
              f"H1/H2={r['h1_d0']:+.2f}/{r['h2_d0']:+.2f} yrs={r['yrs_same']} "
              f"ic01={r['ic_d01']:+.3f} ic1={r['ic_d1']:+.3f} | rawSR={r['raw_sr_d0']:+5.2f} ({r['trades']}tr) | {r['yr_ics']}")

    # Bar targets: signal known at close[t], fills at open[t+1], exits at close[t+H] (strictly t+H < DEV_N)
    def fwd_bar_ret(H: int) -> np.ndarray:
        out = np.full(DEV_N, np.nan)
        out[:DEV_N - H] = close_px[H:] / open_px[1:DEV_N - H + 1] - 1.0
        return out

    yb1, yb3, yb6, yb12, yb24 = fwd_bar_ret(1), fwd_bar_ret(3), fwd_bar_ret(6), fwd_bar_ret(12), fwd_bar_ret(24)
    bar_cols = [c for c in df_bar.columns if c not in ("timestamp", "hour", "b_in_day")]
    bar_rows = []
    for col in bar_cols:
        x = df_bar[col].to_numpy(dtype=float)
        st1 = ic_stats(x, yb1, yrs_b)
        st6 = ic_stats(x, yb6, yrs_b)
        st12 = ic_stats(x, yb12, yrs_b)
        st24 = ic_stats(x, yb24, yrs_b)
        grp = col.split("_")[0]
        # Simple 1-bar signal test: hold sign(x[t-1]) during bar t (zero lookahead!)
        pos_h = np.r_[0.0, np.sign(np.nan_to_num(x[:-1], nan=0.0))]
        bt1 = hourly_path_backtest(pos_h, open_px, close_px, COST_BP)
        bar_rows.append(dict(
            feature=col, group=grp, ic_1=st1["ic"], t_1=st1["t"],
            ic_6=st6["ic"], t_6=st6["t"], ic_12=st12["ic"], t_12=st12["t"],
            h1_6=st6["h1"], h2_6=st6["h2"], yrs_same_6=f"{st6['yrs_same']}/{st6['yrs_tot']}",
            yr_ics_6=st6["yr_str"], ic_24=st24["ic"],
            raw_sr_h1=bt1["sr"], trades_h1=bt1["trades"],
        ))
    ev_bar = pd.DataFrame(bar_rows).sort_values("t_6", key=lambda s: s.abs(), ascending=False)
    ev_bar.to_csv(OUT_DIR / "feature_eval_bar.csv", index=False)

    print("\n=== BAR FEATURES (signal at close[t] -> open[t+1]..close[t+H], purged DEV, sorted by |t_6|) ===")
    for _, r in ev_bar.head(28).iterrows():
        print(f"  {r['feature']:26s} [{r['group']:3s}] H1={r['ic_1']:+.3f}({r['t_1']:+5.2f}) "
              f"H6={r['ic_6']:+.3f}({r['t_6']:+5.2f}) H12={r['ic_12']:+.3f}({r['t_12']:+5.2f}) "
              f"H1/H2={r['h1_6']:+.2f}/{r['h2_6']:+.2f} yrs={r['yrs_same_6']} | {r['yr_ics_6']}")

    # Quick diagnostic: check SIMPLE vs LINKED headline combinations on exact same-period hourly-path Sharpe
    # ZERO threshold tuning — strictly fixed sign(feature) with 2.5bp/side!
    print("\n=== APPLES-TO-APPLES FULL-PATH HOURLY SHARPE (DAY HOLD 08->20, UNIT SIGN, 2.5bp/side, NO DD PENALTY) ===")
    comparisons = [
        ("s_open_news_net (simple all-9 sum)", df_day["s_open_news_net"].values, +1),
        ("s_open_news_str (simple all-9 wt)", df_day["s_open_news_str"].values, +1),
        ("cw_ene_po (single leg)", df_day["cw_ene_po"].values, +1),
        ("cw_sup_ac (single leg, -sgn)", df_day["cw_sup_ac"].values, -1),
        ("cw_inv_ac (single leg)", df_day["cw_inv_ac"].values, +1),
        ("cw_inv_po (single leg, -sgn)", df_day["cw_inv_po"].values, -1),
        ("lk_ene_sup_spread (2-leg)", df_day["lk_ene_sup_spread"].values, +1),
        ("lk_triangle_net (3-leg ENE-SUP+INV_ac)", df_day["lk_triangle_net"].values, +1),
        ("lk_triangle_full (5-leg core)", df_day["lk_triangle_full"].values, +1),
        ("lk_tight_minus_glut (asymm bull/bear)", df_day["lk_tight_minus_glut"].values, +1),
        ("lk_open_surprise_core (causal E_prior)", df_day["lk_open_surprise_core"].values, +1),
        ("lk_prev_intra_raw_rev (lag d-1)", df_day["lk_prev_intra_raw_rev"].values, +1),
        ("lk_prev_intra_surp_rev (lag d-1 surp)", df_day["lk_prev_intra_surp_rev"].values, +1),
        ("lk_chain_24h_core (tri + 0.5 prev_surp)", df_day["lk_chain_24h_core"].values, +1),
        ("lk_inv_rare_minus_ene_rare (rare only)", df_day["lk_inv_rare_minus_ene_rare"].values, +1),
        ("lk_ene_sup_confirm (agree vs clash)", df_day["lk_ene_sup_confirm"].values, +1),
        ("lk_ene_inv_agree", df_day["lk_ene_inv_agree"].values, +1),
    ]
    comp_out = []
    for label, x, sg in comparisons:
        pos_d = np.sign(np.nan_to_num(x, nan=0.0)) * sg
        pos_h = np.repeat(pos_d, 12)
        bt = hourly_path_backtest(pos_h, open_px, close_px, COST_BP)
        # Also report zero-cost gross Sharpe and per-year SR!
        bt0 = hourly_path_backtest(pos_h, open_px, close_px, 0.0)
        ysr = []
        for yr in range(2021, 2027):
            m = yrs_b == yr
            # slice exact year
            idx = np.flatnonzero(m)
            # compute yearly hourly returns using global pos_h
            prev_p = np.r_[0.0, pos_h[:-1]][idx]
            turn = np.abs(pos_h[idx] - prev_p)
            hr = pos_h[idx] * (close_px[idx] / open_px[idx] - 1.0) - turn * (COST_BP * 1e-4)
            sd_y = np.std(hr, ddof=1)
            ysr.append(f"{yr%100}:{np.mean(hr)/sd_y*ANNUAL_H:+.2f}" if sd_y > 0 else f"{yr%100}:0.00")
        print(f"  {label:40s} | netSR={bt['sr']:+5.2f} grossSR={bt0['sr']:+5.2f} ret={bt['ret_pct']:+6.1f}% "
              f"tr={bt['trades']:3d} act={bt['active_pct']:4.1f}% | {' '.join(ysr)}")
        comp_out.append(dict(label=label, net_sr=bt["sr"], gross_sr=bt0["sr"], ret_pct=bt["ret_pct"],
                             trades=bt["trades"], active_pct=bt["active_pct"], yr_sr=" ".join(ysr)))

    # Also check: does lk_prev_intra_raw_rev simply pick up a constant negative drift / count?
    print("\n=== SANITY CHECK ON PREV-DAY INTRADAY REVERSAL (COUNT vs BIAS vs SURPRISE) ===")
    d_ret = y_d0 * 1e4
    for nm, col in [
        ("lk_prev_intra_raw_rev", "lk_prev_intra_raw_rev"),
        ("lk_prev_intra_cnt", "lk_prev_intra_cnt"),
        ("lk_prev_intra_surp_rev", "lk_prev_intra_surp_rev"),
        ("lk_open_surprise_core", "lk_open_surprise_core"),
        ("lk_triangle_net", "lk_triangle_net"),
    ]:
        x = df_day[col].values
        print(f"  {nm:26s}: mean={x.mean():+.3f} std={x.std():.3f} corr(y_d0)={np.corrcoef(x, d_ret)[0,1]:+.3f}")

    # Quick check of pairwise correlation between simple price mom & linked news triangle!
    print("\n=== CORRELATION CHECK: NEWS vs MOMENTUM (ORTHOGONALITY) ===")
    sub_b = df_bar[["lk_triangle_open", "lk_triangle_full", "lk_in_surp_core_r12", "lk_raw_in_core_r12_rev", "rg_r08_open_ret", "rg_vmom_6", "rg_vmom_24", "rg_vmom_120"]].dropna()
    print(sub_b.corr().round(3).to_string())

    # Check thresholded triangle_net (|tri_net - mean| >= 2 vs >= 1) — just note center!
    print("\n=== DISTRIBUTION OF lk_triangle_net & lk_triangle_full (DEV) ===")
    for col in ["lk_triangle_net", "lk_triangle_full", "lk_tight_minus_glut"]:
        vals = df_day[col].values
        print(f"  {col:22s}: mean={vals.mean():+.3f} med={np.median(vals):+.2f} std={vals.std():.2f} min={vals.min():.1f} max={vals.max():.1f}")

    # Check secondary 6 categories combined (unit sign from dev sign check — labeled exploratory!)
    # AND check un-tuned intraday continuation: sign(r08) held 09:00..19:00
    pos_r08 = np.zeros(DEV_N, dtype=float)
    r08_bars = close_px[0::12] / open_px[0::12] - 1.0
    for d_i in range(DEV_DAYS):
        pos_r08[d_i * 12 + 1 : d_i * 12 + 12] = np.sign(r08_bars[d_i])
    bt_r08 = hourly_path_backtest(pos_r08, open_px, close_px, COST_BP)
    bt_r08_g = hourly_path_backtest(pos_r08, open_px, close_px, 0.0)
    print(f"\n=== SIMPLE PRICE REFERENCE (09:00..19:00) ===")
    print(f"  sign(r08) held 09..19 (zero tuning)      | netSR={bt_r08['sr']:+5.2f} grossSR={bt_r08_g['sr']:+5.2f} "
          f"ret={bt_r08['ret_pct']:+6.1f}% tr={bt_r08['trades']:4d} act={bt_r08['active_pct']:4.1f}%")
    # Check news + opening continuation agreement filter (09:00..19:00): agree vs disagree!
    pos_ag = np.zeros(DEV_N, dtype=float)
    tri_d = df_day["lk_triangle_net"].values
    for d_i in range(DEV_DAYS):
        s_t = np.sign(tri_d[d_i])
        s_r = np.sign(r08_bars[d_i])
        if s_t != 0 and s_t == s_r:
            pos_ag[d_i * 12 + 1 : d_i * 12 + 12] = s_t
    bt_ag = hourly_path_backtest(pos_ag, open_px, close_px, COST_BP)
    bt_ag_g = hourly_path_backtest(pos_ag, open_px, close_px, 0.0)
    print(f"  sign(tri_net)==sign(r08) 09..19 (agree)  | netSR={bt_ag['sr']:+5.2f} grossSR={bt_ag_g['sr']:+5.2f} "
          f"ret={bt_ag['ret_pct']:+6.1f}% tr={bt_ag['trades']:4d} act={bt_ag['active_pct']:4.1f}%")

    # Also check: lk_triangle_full center-free = pure bull_tight - bear_glut? Print its year-by-year SR with mean 0!
    summary = dict(
        dev_n=DEV_N, dev_days=DEV_DAYS,
        dev_start=str(h["timestamp"].iloc[0]), dev_end=str(h["timestamp"].iloc[-1]),
        dev_news_count=int(len(n)),
        prefix_passed=bool(pchk["passed"]),
        comparisons=comp_out,
        r08_bt=bt_r08, r08_gross_sr=bt_r08_g["sr"],
        agree_bt=bt_ag, agree_gross_sr=bt_ag_g["sr"],
    )
    (OUT_DIR / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved tables to", OUT_DIR)


if __name__ == "__main__":
    main()
