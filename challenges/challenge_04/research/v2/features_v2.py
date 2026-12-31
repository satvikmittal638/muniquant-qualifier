"""Chall4 v2 causal, live-safe feature module (strictly independent research).

Builds on `inventory_chain` (for benchmark comparison) and adds genuinely new
rare-class cross-links, intraday arrival-window stories, and regime-gated
exhaustion features discovered on DEV rows 0..16,751 ONLY (cutoff 2026-04-24).

Live-safe contract:
  Uses ONLY hourly `timestamp`, `open` (= prev close for t>=1), `close`,
  `volume_lots`, and news with `tradable_from_bar <= timestamp[t]`.
  Zero dependency on `high`, `low`, or `avg_spread_usd`.
  Zero lookahead, zero bfill, zero full-sample statistics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _prep_news(h: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
    max_ts = h["timestamp"].iloc[-1]
    bmap = {ts: i for i, ts in enumerate(h["timestamp"])}
    nc = n.loc[n["tradable_from_bar"] <= max_ts].copy()
    bi = nc["tradable_from_bar"].map(bmap)
    nc = nc.loc[bi.notna()].copy()
    nc["bi"] = bi.loc[bi.notna()].astype(int).values
    nc["di"] = nc["bi"].values // 12
    nc["hr_t"] = nc["tradable_from_bar"].dt.hour.values
    nc["sgn"] = np.where(nc["sentiment"].values == "positive", 1.0, -1.0)
    return nc


def _day_sum(nf: pd.DataFrame, n_days: int, cat: str, wins: tuple[str, ...],
             hr_range: tuple[int, int] | None = None, sgn_val: int | None = None,
             cnt: bool = False) -> np.ndarray:
    out = np.zeros(n_days, dtype=float)
    if len(nf) == 0:
        return out
    m = (nf["category"].values == cat) & np.isin(nf["window"].values, wins)
    if hr_range is not None:
        m &= (nf["hr_t"].values >= hr_range[0]) & (nf["hr_t"].values <= hr_range[1])
    if sgn_val is not None:
        m &= (nf["sgn"].values == sgn_val)
    sub = nf.loc[m]
    if len(sub) == 0:
        return out
    vals = np.ones(len(sub), dtype=float) if cnt else sub["sgn"].values
    np.add.at(out, sub["di"].values, vals)
    return out


def _shift1(arr: np.ndarray, fill: float = 0.0) -> np.ndarray:
    out = np.full_like(arr, fill, dtype=float)
    if len(arr) > 1:
        out[1:] = arr[:-1]
    return out


def build_day_features_v2(h: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
    """One row per trading day (requires len(h) % 12 == 0).

    Strictly causal at DAY d's 08:00 OPEN:
      - Opening news tradable_from_bar == day d 08:00 (after_close d-1 + pre_open d)
      - Intraday news and prices strictly from days 0 .. d-1 ONLY (NO day-d price bars).
    """
    n_bars = len(h)
    assert n_bars % 12 == 0, "Expected multiple of 12 bars"
    n_days = n_bars // 12
    nf = _prep_news(h, n)

    open_cnt = np.zeros(n_days, dtype=float)
    if len(nf) > 0:
        m_o = (nf["hr_t"].values == 8)
        np.add.at(open_cnt, nf.loc[m_o, "di"].values, 1.0)
    avail = (open_cnt > 0).astype(int)

    # --- Benchmark: exact inventory_chain (challenges/challenge_04/bot/policy.py) ---
    inv_po_neg = (_day_sum(nf, n_days, "INVENTORIES", ("pre_open",), sgn_val=-1, cnt=True) > 0).astype(int)
    inv_ac_pos = (_day_sum(nf, n_days, "INVENTORIES", ("after_close",), sgn_val=+1, cnt=True) > 0).astype(int)
    phys_pre = np.sign(_day_sum(nf, n_days, "PHYSICAL_DEMAND", ("pre_open",))).astype(int)
    phys_aft = np.sign(_day_sum(nf, n_days, "PHYSICAL_DEMAND", ("after_close",))).astype(int)
    phys_both = np.sign(
        _day_sum(nf, n_days, "PHYSICAL_DEMAND", ("pre_open", "after_close"))
    ).astype(int)
    inv_in_pos_d = (_day_sum(nf, n_days, "INVENTORIES", ("intraday",), sgn_val=+1, cnt=True) > 0).astype(int)
    warn = _shift1(inv_in_pos_d, 0.0).astype(int)

    stock = 2 * inv_po_neg - 1
    ic_raw = np.clip(stock + inv_ac_pos - phys_both, -2, 2)
    ic_bench = np.where(warn == 1, np.minimum(ic_raw, 0), ic_raw) * avail
    pre_raw = np.clip(stock + inv_ac_pos - phys_pre, -2, 2)
    pre_bench = np.where(warn == 1, np.minimum(pre_raw, 0), pre_raw) * avail

    # --- NEW v2 RARE-CLASS CROSS-LINKS & MULTI-DAY STORIES ---
    # 1. GEOPOLITICS x TRADE_POLICY synchronized opening agreement (symmetric XNOR!)
    geop_op = _day_sum(nf, n_days, "GEOPOLITICS", ("pre_open", "after_close"))
    trad_op = _day_sum(nf, n_days, "TRADE_POLICY", ("pre_open", "after_close"))
    v2_geop_trad_agree = (np.sign(geop_op) * np.sign(trad_op)).astype(int) * avail
    v2_geop_trad_both_pos = ((geop_op > 0) & (trad_op > 0)).astype(int) * avail
    v2_geop_trad_both_neg = ((geop_op < 0) & (trad_op < 0)).astype(int) * avail
    v2_geop_trad_clash = (((geop_op > 0) & (trad_op < 0)) | ((geop_op < 0) & (trad_op > 0))).astype(int) * avail

    # 2. ANALYST_RESEARCH intraday arrival-hour timing (day d-1 -> day d!)
    anal_14_16_d = _day_sum(nf, n_days, "ANALYST_RESEARCH", ("intraday",), hr_range=(14, 16))
    anal_17_19_d = _day_sum(nf, n_days, "ANALYST_RESEARCH", ("intraday",), hr_range=(17, 19))
    v2_anal_mid_prev = np.sign(_shift1(anal_14_16_d, 0.0)).astype(int) * avail
    v2_anal_late_prev_rev = -np.sign(_shift1(anal_17_19_d, 0.0)).astype(int) * avail

    # 3. ANALYST_RESEARCH opening window contrast (pre_open - after_close)
    anal_po = _day_sum(nf, n_days, "ANALYST_RESEARCH", ("pre_open",))
    anal_ac = _day_sum(nf, n_days, "ANALYST_RESEARCH", ("after_close",))
    v2_anal_win_spread = np.sign(anal_po - anal_ac).astype(int) * avail

    # 4. TRADE_POLICY late-intraday reversal (day d-1 17:00..19:00 -> day d)
    trad_17_19_d = _day_sum(nf, n_days, "TRADE_POLICY", ("intraday",), hr_range=(17, 19))
    v2_trad_late_prev_rev = -np.sign(_shift1(trad_17_19_d, 0.0)).astype(int) * avail

    # 5. Evening rare-class divergence: TRADE_POLICY after_close vs ANALYST_RESEARCH after_close
    trad_ac = _day_sum(nf, n_days, "TRADE_POLICY", ("after_close",))
    v2_trad_ac_minus_anal_ac = np.sign(trad_ac - anal_ac).astype(int) * avail

    # 6. Supply/energy rare intraday shock bursts on day d-1 (diagnostic / ablation)
    sup_in_neg_cnt_d = _day_sum(nf, n_days, "SUPPLY_DISRUPTION", ("intraday",), sgn_val=-1, cnt=True)
    ene_in_neg_cnt_d = _day_sum(nf, n_days, "ENERGY_COSTS", ("intraday",), sgn_val=-1, cnt=True)
    v2_sup_in_neg_prev = (_shift1(sup_in_neg_cnt_d, 0.0) >= 1).astype(int) * avail
    v2_sup_in_neg_burst_prev = (_shift1(sup_in_neg_cnt_d, 0.0) >= 2).astype(int) * avail
    v2_ene_in_neg_prev = (_shift1(ene_in_neg_cnt_d, 0.0) >= 1).astype(int) * avail

    # 7. Physical demand opening vs prior-day intraday contradiction (exploratory)
    phys_in_d = _day_sum(nf, n_days, "PHYSICAL_DEMAND", ("intraday",))
    prev_phys_in = _shift1(phys_in_d, 0.0)
    v2_phys_contra = (np.sign(phys_both) * np.sign(prev_phys_in) == -1).astype(int) * (-phys_both) * avail

    # 8. Causal rolling late-day continuation/reversal correlation (prior 60 completed days!)
    op = h["open"].astype(float).values.reshape(n_days, 12)
    cl = h["close"].astype(float).values.reshape(n_days, 12)
    br_d = (cl / op - 1.0) * 1e4
    r_08_17 = br_d[:, :10].sum(axis=1)
    r_18_19 = br_d[:, 10:].sum(axis=1)
    # Shift by 1 day so row d uses ONLY days <= d-1!
    s_early = pd.Series(_shift1(r_08_17, np.nan))
    s_late = pd.Series(_shift1(r_18_19, np.nan))
    v2_causal_late_corr60 = s_early.rolling(60, min_periods=20).corr(s_late).values
    # Causal rolling 08:00 -> 09..19 continuation corr (prior 60 completed days)
    s_08 = pd.Series(_shift1(br_d[:, 0], np.nan))
    s_09_19 = pd.Series(_shift1(br_d[:, 1:].sum(axis=1), np.nan))
    v2_causal_r08_corr60 = s_08.rolling(60, min_periods=20).corr(s_09_19).values

    # 9. Causal prior-day return & intraday efficiency (for diagnostics/conditioning)
    d_ret_prev = _shift1((cl[:, 11] / op[:, 0] - 1.0) * 1e4, np.nan)
    abs_sum_prev = _shift1(np.abs(br_d).sum(axis=1), np.nan)
    v2_prev_eff = d_ret_prev / np.where(abs_sum_prev > 1e-6, abs_sum_prev, np.nan)

    # --- Raw composite rule candidates (zero fitted weights, integer caps 2 & 3) ---
    rare_gt_anal = v2_geop_trad_agree + v2_anal_mid_prev
    rare_v2 = v2_geop_trad_agree + v2_anal_mid_prev + v2_trad_late_prev_rev
    rare_all = v2_geop_trad_agree + v2_anal_mid_prev + v2_anal_late_prev_rev + v2_trad_late_prev_rev

    df = pd.DataFrame({
        "date": pd.to_datetime(h["timestamp"].iloc[::12].values).normalize(),
        "day_idx": np.arange(n_days),
        "avail": avail,
        # Benchmark
        "ic_bench": ic_bench.astype(int),
        "pre_bench": pre_bench.astype(int),
        # Raw v2 signals (orthogonal / rare-story)
        "v2_geop_trad_agree": v2_geop_trad_agree,
        "v2_geop_trad_both_pos": v2_geop_trad_both_pos,
        "v2_geop_trad_both_neg": v2_geop_trad_both_neg,
        "v2_geop_trad_clash": v2_geop_trad_clash,
        "v2_anal_mid_prev": v2_anal_mid_prev,
        "v2_anal_late_prev_rev": v2_anal_late_prev_rev,
        "v2_anal_win_spread": v2_anal_win_spread,
        "v2_trad_late_prev_rev": v2_trad_late_prev_rev,
        "v2_trad_ac_minus_anal_ac": v2_trad_ac_minus_anal_ac,
        "v2_sup_in_neg_prev": v2_sup_in_neg_prev,
        "v2_sup_in_neg_burst_prev": v2_sup_in_neg_burst_prev,
        "v2_ene_in_neg_prev": v2_ene_in_neg_prev,
        "v2_phys_contra": v2_phys_contra,
        "v2_causal_late_corr60": v2_causal_late_corr60,
        "v2_causal_r08_corr60": v2_causal_r08_corr60,
        "v2_d_ret_prev": d_ret_prev,
        "v2_prev_eff": v2_prev_eff,
        # Integer target candidates (clean, interpretable, zero tuned thresholds)
        "c_gt_standalone": v2_geop_trad_agree,
        "c_anal_mid_standalone": v2_anal_mid_prev,
        "c_rare_v2_standalone": np.clip(rare_v2, -2, 2),
        "c_ic_plus_gt_c2": np.clip(ic_bench + v2_geop_trad_agree, -2, 2),
        "c_ic_plus_gt_c3": np.clip(ic_bench + v2_geop_trad_agree, -3, 3),
        "c_ic_plus_anal_c2": np.clip(ic_bench + v2_anal_mid_prev, -2, 2),
        "c_ic_plus_gt_anal_c2": np.clip(ic_bench + rare_gt_anal, -2, 2),
        "c_ic_plus_gt_anal_c3": np.clip(ic_bench + rare_gt_anal, -3, 3),
        "c_pre_plus_gt_anal_c2": np.clip(pre_bench + rare_gt_anal, -2, 2),
        "c_ic_plus_gt_anal_late_c2": np.clip(ic_bench + rare_gt_anal + v2_anal_late_prev_rev, -2, 2),
        "c_ic_plus_rare_v2_c2": np.clip(ic_bench + rare_v2, -2, 2),
        "c_ic_plus_rare_v2_c3": np.clip(ic_bench + rare_v2, -3, 3),
        "c_ic_plus_rare_all_c2": np.clip(ic_bench + rare_all, -2, 2),
        "c_ic_plus_rare_all_c3": np.clip(ic_bench + rare_all, -3, 3),
        "c_ic_veto_plus_sup_burst_c2": np.clip(ic_bench + v2_sup_in_neg_burst_prev, -2, 2),
        "c_ic_plus_phys_contra_c2": np.clip(ic_bench + v2_phys_contra, -2, 2),
        # Underlying components exposed for auditing
        "comp_stock": stock,
        "comp_inv_ac_pos": inv_ac_pos,
        "comp_phys_both": phys_both,
        "comp_warn": warn,
    })
    return df


def build_bar_features_v2(h: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
    """Arbitrary-prefix-safe hourly bar features, causal at CLOSE of bar t.

    Includes intraday regime-gated late-day reversal/continuation signals and
    08:00-agreement overlays without ever peeking past bar t.
    """
    n_bars = len(h)
    ts = h["timestamp"]
    hr = ts.dt.hour.values
    b_in_day = hr - 8  # 0..11
    op = h["open"].astype(float).values
    cl = h["close"].astype(float).values
    br = (cl / op - 1.0) * 1e4

    # Track per-day completed cumulative return strictly causally (prefix-safe!)
    r_08_b = np.zeros(n_bars, dtype=float)
    r_cum_day = np.zeros(n_bars, dtype=float)
    cur_r08 = 0.0
    cur_cum = 0.0
    # Rolling prior-60 completed days (r_08..17, r_18..19) and (r_08, r_09..19)
    hist_e: list[float] = []
    hist_l: list[float] = []
    hist_08: list[float] = []
    hist_09: list[float] = []
    late_corr = np.full(n_bars, np.nan, dtype=float)
    r08_corr = np.full(n_bars, np.nan, dtype=float)

    def _corr_tail(a: list[float], b: list[float], w: int = 60, minp: int = 20) -> float:
        m = min(len(a), w)
        if m < minp:
            return np.nan
        xa = np.asarray(a[-m:], dtype=float)
        xb = np.asarray(b[-m:], dtype=float)
        if np.std(xa) < 1e-12 or np.std(xb) < 1e-12:
            return np.nan
        return float(np.corrcoef(xa, xb)[0, 1])

    cur_e = 0.0
    cur_l = 0.0
    cur_09 = 0.0
    lc_val = np.nan
    rc_val = np.nan
    for i in range(n_bars):
        bid = b_in_day[i]
        if bid == 0:
            cur_r08 = br[i]
            cur_cum = br[i]
            cur_e = br[i]
            cur_l = 0.0
            cur_09 = 0.0
            lc_val = _corr_tail(hist_e, hist_l)
            rc_val = _corr_tail(hist_08, hist_09)
        else:
            cur_cum += br[i]
            cur_09 += br[i]
            if bid <= 9:
                cur_e += br[i]
            else:
                cur_l += br[i]
        r_08_b[i] = cur_r08
        r_cum_day[i] = cur_cum
        late_corr[i] = lc_val
        r08_corr[i] = rc_val
        if bid == 11:
            hist_e.append(cur_e)
            hist_l.append(cur_l)
            hist_08.append(cur_r08)
            hist_09.append(cur_09)

    # Opening-bar news broadcasted across the day (prefix-safe!)
    nf = _prep_news(h, n)
    def open_bcast(cat: str, wins: tuple[str, ...], sgn_val: int | None = None, cnt: bool = False) -> np.ndarray:
        v = np.zeros(n_bars, dtype=float)
        if len(nf) > 0:
            m = (nf["hr_t"].values == 8) & (nf["category"].values == cat) & np.isin(nf["window"].values, wins)
            if sgn_val is not None:
                m &= (nf["sgn"].values == sgn_val)
            sub = nf.loc[m]
            if len(sub) > 0:
                vals = np.ones(len(sub), dtype=float) if cnt else sub["sgn"].values
                np.add.at(v, sub["bi"].values, vals)
        out = np.zeros(n_bars, dtype=float)
        cur = 0.0
        for i in range(n_bars):
            if b_in_day[i] == 0:
                cur = v[i]
            out[i] = cur
        return out

    # Track prior-day intraday events (committed ONLY after day closes at bid==11!)
    def prev_day_intra_bcast(cat: str, hr_range: tuple[int, int] | None = None, sgn_val: int | None = None) -> np.ndarray:
        ev = np.zeros(n_bars, dtype=float)
        if len(nf) > 0:
            m = (nf["window"].values == "intraday") & (nf["category"].values == cat)
            if hr_range is not None:
                m &= (nf["hr_t"].values >= hr_range[0]) & (nf["hr_t"].values <= hr_range[1])
            if sgn_val is not None:
                m &= (nf["sgn"].values == sgn_val)
            sub = nf.loc[m]
            if len(sub) > 0:
                np.add.at(ev, sub["bi"].values, sub["sgn"].values)
        out = np.zeros(n_bars, dtype=float)
        prev_tot = 0.0
        cur_tot = 0.0
        for i in range(n_bars):
            if b_in_day[i] == 0:
                cur_tot = 0.0
            cur_tot += ev[i]
            out[i] = prev_tot
            if b_in_day[i] == 11:
                prev_tot = cur_tot
        return out

    open_any = np.zeros(n_bars, dtype=float)
    if len(nf) > 0:
        m_o = (nf["hr_t"].values == 8)
        tmp = np.zeros(n_bars, dtype=float)
        np.add.at(tmp, nf.loc[m_o, "bi"].values, 1.0)
        cur_a = 0.0
        for i in range(n_bars):
            if b_in_day[i] == 0:
                cur_a = float(tmp[i] > 0)
            open_any[i] = cur_a

    inv_po_neg_b = (open_bcast("INVENTORIES", ("pre_open",), -1, cnt=True) > 0).astype(int)
    inv_ac_pos_b = (open_bcast("INVENTORIES", ("after_close",), +1, cnt=True) > 0).astype(int)
    phys_both_b = np.sign(open_bcast("PHYSICAL_DEMAND", ("pre_open", "after_close"))).astype(int)
    warn_b = (prev_day_intra_bcast("INVENTORIES", sgn_val=+1) > 0).astype(int)
    stock_b = 2 * inv_po_neg_b - 1
    ic_b = np.where(warn_b == 1, np.minimum(np.clip(stock_b + inv_ac_pos_b - phys_both_b, -2, 2), 0),
                    np.clip(stock_b + inv_ac_pos_b - phys_both_b, -2, 2)) * open_any.astype(int)

    geop_op_b = open_bcast("GEOPOLITICS", ("pre_open", "after_close"))
    trad_op_b = open_bcast("TRADE_POLICY", ("pre_open", "after_close"))
    gt_b = (np.sign(geop_op_b) * np.sign(trad_op_b)).astype(int) * open_any.astype(int)
    anal_mid_b = np.sign(prev_day_intra_bcast("ANALYST_RESEARCH", hr_range=(14, 16))).astype(int) * open_any.astype(int)
    anal_late_rev_b = -np.sign(prev_day_intra_bcast("ANALYST_RESEARCH", hr_range=(17, 19))).astype(int) * open_any.astype(int)
    trad_late_rev_b = -np.sign(prev_day_intra_bcast("TRADE_POLICY", hr_range=(17, 19))).astype(int) * open_any.astype(int)

    # Regime-gated late-day signal: known at CLOSE of 17:00 bar (b_in_day == 9), acts on 18:00..19:00!
    # Zero lookahead: uses causal 60-day corr of (08..17 -> 18..19)!
    late_gate_sig = np.zeros(n_bars, dtype=float)
    for i in range(n_bars):
        if b_in_day[i] in (9, 10) and np.isfinite(late_corr[i]) and abs(late_corr[i]) > 0.12:
            # if trending regime, follow cum move; if reverting regime, fade cum move
            late_gate_sig[i] = np.sign(late_corr[i]) * np.sign(r_cum_day[i])

    return pd.DataFrame({
        "timestamp": ts.values,
        "hour": hr,
        "b_in_day": b_in_day,
        "ic_bench": ic_b.astype(int),
        "v2_geop_trad_agree": gt_b,
        "v2_anal_mid_prev": anal_mid_b,
        "v2_anal_late_prev_rev": anal_late_rev_b,
        "v2_trad_late_prev_rev": trad_late_rev_b,
        "v2_r08_ret_bp": r_08_b,
        "v2_r_cum_day_bp": r_cum_day,
        "v2_causal_late_corr60": late_corr,
        "v2_causal_r08_corr60": r08_corr,
        "v2_late_gate_sig": late_gate_sig,
    })
