"""Causal, reproducible feature module for Muniquant Challenge 4 (DEV research).

Live-safe contract:
  Uses ONLY hourly `timestamp`, `open` (== prev close for t>=1), `close`, `volume_lots`,
  and news rows with `tradable_from_bar <= timestamp[t]`.
  Never reads `high`, `low`, or `avg_spread_usd` (not guaranteed on live WS ticks).
  All normalization uses strictly causal expanding or rolling past windows (no bfill,
  no full-sample base rates or statistics).

Note on bar timing:
  At the close of bar t (when evaluating an order that fills at open of bar t+1),
  features at index t use prices up through close[t] and news with tradable_from_bar <= ts[t].
  For 08:00-open day-level evaluation (decision made at tick of prior day's 19:00 bar,
  using news tradable_from_bar <= today's 08:00 open), see `build_day_features(...)`
  which explicitly exposes ONLY opening news (`tradable_from_bar == day 08:00`) and
  prices strictly up through `day-1 19:00 close` (NO day-0 price bars!).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CORE_CATS = ("ENERGY_COSTS", "SUPPLY_DISRUPTION", "INVENTORIES")
WINS = ("after_close", "pre_open", "intraday")


def _wilder_rsi(closes: np.ndarray, n: int = 14) -> np.ndarray:
    """Matches AI_BOT_GUIDE.md Wilder RSI; returns NaN during warmup."""
    out = np.full(len(closes), np.nan, dtype=float)
    if len(closes) <= n:
        return out
    diff = np.diff(closes)
    gains = np.maximum(diff, 0.0)
    losses = np.maximum(-diff, 0.0)
    avg_g = gains[:n].mean()
    avg_l = losses[:n].mean()
    out[n] = (50.0 if avg_g == 0.0 else 100.0) if avg_l == 0.0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    for i in range(n, len(diff)):
        avg_g = (avg_g * (n - 1) + gains[i]) / n
        avg_l = (avg_l * (n - 1) + losses[i]) / n
        out[i + 1] = (50.0 if avg_g == 0.0 else 100.0) if avg_l == 0.0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return out


def _ema_sma_seed(values: np.ndarray, n: int) -> np.ndarray:
    """Matches AI_BOT_GUIDE.md EMA (SMA-seeded after first finite run of length n)."""
    out = np.full(len(values), np.nan, dtype=float)
    finite_idx = np.flatnonzero(np.isfinite(values))
    if len(finite_idx) == 0:
        return out
    start = int(finite_idx[0])
    if len(values) - start < n:
        return out
    alpha = 2.0 / (n + 1.0)
    avg = float(np.mean(values[start:start + n]))
    out[start + n - 1] = avg
    for i in range(start + n, len(values)):
        avg = avg + alpha * (values[i] - avg)
        out[i] = avg
    return out


def _prepare_news_bar_table(h: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
    """Aggregate news causally by bar_idx (strictly filtered to h timestamps)."""
    bmap = {ts: i for i, ts in enumerate(h["timestamp"])}
    bar_idx = n["tradable_from_bar"].map(bmap)
    nf = n.loc[bar_idx.notna()].copy()
    nf["bar_idx"] = bar_idx.loc[bar_idx.notna()].astype(int).values
    nf["sgn"] = np.where(nf["sentiment"] == "positive", 1.0, -1.0)
    nf["wsgn"] = nf["sgn"] * nf["strength"].astype(float)
    return nf


def _expanding_cw_surprise(nf: pd.DataFrame, n_bars: int, prior_strength: float = 20.0) -> np.ndarray:
    """Causal per-bar summed surprise: sum(sgn - E_prior[sgn | cat, win]).

    E_prior is updated ONLY AFTER completing each bar (strictly prior bars,
    seeded at 0.0 with weak Laplace prior `prior_strength`).
    Also returns a dict of per-bar surprise for each core category.
    """
    surp_total = np.zeros(n_bars, dtype=float)
    surp_core = {c: np.zeros(n_bars, dtype=float) for c in CORE_CATS}
    surp_core_ac_po = {c: np.zeros(n_bars, dtype=float) for c in CORE_CATS}
    surp_core_in = {c: np.zeros(n_bars, dtype=float) for c in CORE_CATS}

    if len(nf) == 0:
        return surp_total, surp_core, surp_core_ac_po, surp_core_in

    # Prior counts: (sum_sgn, count) per (cat, win)
    stats: dict[tuple[str, str], list[float]] = {}
    bi_arr = nf["bar_idx"].values
    cat_arr = nf["category"].values
    win_arr = nf["window"].values
    sgn_arr = nf["sgn"].values

    order = np.argsort(bi_arr, kind="mergesort")
    i = 0
    m = len(order)
    while i < m:
        b = int(bi_arr[order[i]])
        j = i
        updates: list[tuple[tuple[str, str], float]] = []
        while j < m and int(bi_arr[order[j]]) == b:
            k = order[j]
            key = (str(cat_arr[k]), str(win_arr[k]))
            sg = float(sgn_arr[k])
            s_prev, c_prev = stats.get(key, [0.0, 0.0])
            mean_prior = s_prev / (c_prev + prior_strength)
            dv = sg - mean_prior
            surp_total[b] += dv
            if key[0] in CORE_CATS:
                surp_core[key[0]][b] += dv
                if key[1] == "intraday":
                    surp_core_in[key[0]][b] += dv
                else:
                    surp_core_ac_po[key[0]][b] += dv
            updates.append((key, sg))
            j += 1
        # Commit updates AFTER scoring all headlines in bar b (order-invariant within bar)
        for key, sg in updates:
            if key not in stats:
                stats[key] = [sg, 1.0]
            else:
                stats[key][0] += sg
                stats[key][1] += 1.0
        i = j

    return surp_total, surp_core, surp_core_ac_po, surp_core_in


def _agg_vec(nf: pd.DataFrame, n_bars: int, mask: np.ndarray, col: str | None = None) -> np.ndarray:
    out = np.zeros(n_bars, dtype=float)
    sub = nf.loc[mask]
    if len(sub) == 0:
        return out
    idx = sub["bar_idx"].values
    vals = np.ones(len(sub), dtype=float) if col is None else sub[col].values
    np.add.at(out, idx, vals)
    return out


def build_day_features(h: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
    """One row per trading day (12 bars/day), strictly causal at DAY d's 08:00 OPEN.

    Information allowed at row d:
      - Opening news with tradable_from_bar == day d 08:00 (after_close of d-1, pre_open of d)
      - Prices & intraday news from days 0 .. d-1 ONLY (ZERO day-d price bars!).
    """
    n_bars = len(h)
    assert n_bars % 12 == 0, "Expected multiple of 12 hourly bars"
    n_days = n_bars // 12

    h_ts = h["timestamp"].values
    h_close = h["close"].astype(float).values
    h_open = h["open"].astype(float).values
    h_vol = h["volume_lots"].astype(float).values

    # Strictly filter news to timestamps <= last bar timestamp in h
    max_ts = h["timestamp"].iloc[-1]
    n_cut = n.loc[n["tradable_from_bar"] <= max_ts].copy()
    nf = _prepare_news_bar_table(h, n_cut)
    nf["day_idx"] = nf["bar_idx"].values // 12

    # Helper for day-level aggregation
    def dsum(cat: str | None, win: str | None, sgn_val: int | None = None, col: str = "sgn") -> np.ndarray:
        out = np.zeros(n_days, dtype=float)
        if len(nf) == 0:
            return out
        m = np.ones(len(nf), dtype=bool)
        if cat is not None:
            m &= (nf["category"].values == cat)
        if win is not None:
            m &= (nf["window"].values == win)
        if sgn_val is not None:
            m &= (nf["sgn"].values == sgn_val)
        sub = nf.loc[m]
        if len(sub) == 0:
            return out
        vals = np.ones(len(sub), dtype=float) if col == "cnt" else sub[col].values
        np.add.at(out, sub["day_idx"].values, vals)
        return out

    # Opening (after_close + pre_open) simple baseline
    open_mask_bar = (nf["bar_idx"].values % 12 == 0) if len(nf) else np.zeros(0, dtype=bool)
    open_cnt = np.zeros(n_days, dtype=float)
    open_net = np.zeros(n_days, dtype=float)
    open_str = np.zeros(n_days, dtype=float)
    if len(nf):
        sub_o = nf.loc[open_mask_bar]
        np.add.at(open_cnt, sub_o["day_idx"].values, 1.0)
        np.add.at(open_net, sub_o["day_idx"].values, sub_o["sgn"].values)
        np.add.at(open_str, sub_o["day_idx"].values, sub_o["wsgn"].values)

    # Core-3 opening components (all tradable at day d 08:00)
    ene_po = dsum("ENERGY_COSTS", "pre_open")
    ene_po_p = dsum("ENERGY_COSTS", "pre_open", +1, "cnt")
    ene_po_n = dsum("ENERGY_COSTS", "pre_open", -1, "cnt")
    ene_ac = dsum("ENERGY_COSTS", "after_close")
    ene_ac_n = dsum("ENERGY_COSTS", "after_close", -1, "cnt")

    sup_ac = dsum("SUPPLY_DISRUPTION", "after_close")
    sup_ac_p = dsum("SUPPLY_DISRUPTION", "after_close", +1, "cnt")
    sup_ac_n = dsum("SUPPLY_DISRUPTION", "after_close", -1, "cnt")
    sup_po = dsum("SUPPLY_DISRUPTION", "pre_open")
    sup_po_p = dsum("SUPPLY_DISRUPTION", "pre_open", +1, "cnt")
    sup_po_n = dsum("SUPPLY_DISRUPTION", "pre_open", -1, "cnt")

    inv_po = dsum("INVENTORIES", "pre_open")
    inv_po_p = dsum("INVENTORIES", "pre_open", +1, "cnt")
    inv_po_n = dsum("INVENTORIES", "pre_open", -1, "cnt")
    inv_ac = dsum("INVENTORIES", "after_close")
    inv_ac_p = dsum("INVENTORIES", "after_close", +1, "cnt")
    inv_ac_n = dsum("INVENTORIES", "after_close", -1, "cnt")

    # Prior day intraday core-3 (shifted by +1 day so strictly day d-1!)
    prev_ene_in = np.r_[0.0, dsum("ENERGY_COSTS", "intraday")[:-1]]
    prev_sup_in = np.r_[0.0, dsum("SUPPLY_DISRUPTION", "intraday")[:-1]]
    prev_inv_in = np.r_[0.0, dsum("INVENTORIES", "intraday")[:-1]]
    prev_ene_in_cnt = np.r_[0.0, dsum("ENERGY_COSTS", "intraday", None, "cnt")[:-1]]
    prev_sup_in_cnt = np.r_[0.0, dsum("SUPPLY_DISRUPTION", "intraday", None, "cnt")[:-1]]
    prev_inv_in_cnt = np.r_[0.0, dsum("INVENTORIES", "intraday", None, "cnt")[:-1]]

    # Causal expanding surprise at 08:00 bar (bar_idx = 12*d) and prior day intraday
    surp_tot_b, _, surp_acpo_b, surp_in_b = _expanding_cw_surprise(nf, n_bars, prior_strength=20.0)
    surp_open_core = sum(surp_acpo_b[c] for c in CORE_CATS)[0::12]
    surp_open_all = surp_tot_b[0::12]
    # Prior day intraday surprise (sum bars 1..11 of day d-1)
    prev_surp_in_core = np.zeros(n_days, dtype=float)
    in_day_sum = np.zeros(n_days, dtype=float)
    for c in CORE_CATS:
        arr = surp_in_b[c].reshape(n_days, 12).sum(axis=1)
        in_day_sum += arr
    prev_surp_in_core[1:] = in_day_sum[:-1]

    # Secondary 6 categories opening (unit sign, separate from core 3)
    sec_trad_ac = dsum("TRADE_POLICY", "after_close")
    sec_phys_po = dsum("PHYSICAL_DEMAND", "pre_open")
    sec_geop_po = dsum("GEOPOLITICS", "pre_open")
    sec_anal_ac = dsum("ANALYST_RESEARCH", "after_close")
    sec_anal_po = dsum("ANALYST_RESEARCH", "pre_open")
    sec_prod_po = dsum("PRODUCTION", "pre_open")
    sec_macr_po = dsum("MACRO", "pre_open")

    # Day d-1 prices ONLY (shifted so day d uses open[d] == close[d-1] as latest known price!)
    d_open = h_open[0::12]
    d_close = h_close[11::12]
    d_ret_past1 = np.full(n_days, np.nan, dtype=float)
    d_ret_past5 = np.full(n_days, np.nan, dtype=float)
    d_ret_past20 = np.full(n_days, np.nan, dtype=float)
    d_vol_prev = np.full(n_days, np.nan, dtype=float)
    if n_days > 1:
        d_ret_past1[1:] = np.log(d_close[:-1] / d_open[:-1])
        d_vol_prev[1:] = h_vol.reshape(n_days, 12).sum(axis=1)[:-1]
    if n_days > 5:
        d_ret_past5[5:] = np.log(d_close[4:-1] / d_open[:-5])
    if n_days > 20:
        d_ret_past20[20:] = np.log(d_close[19:-1] / d_open[:-20])
    rv20_prev = pd.Series(d_ret_past1).rolling(20, min_periods=5).std().values

    # Real-world linked headline features
    bull_tight = ene_po_p + sup_ac_n + inv_po_n + inv_ac_p
    bear_glut = ene_po_n + sup_ac_p + inv_po_p + inv_ac_n
    tight_minus_glut = bull_tight - bear_glut
    tight_imbalance = tight_minus_glut / (bull_tight + bear_glut + 1.0)
    open_core_cnt = ene_po_p + ene_po_n + sup_ac_p + sup_ac_n + inv_po_p + inv_po_n + inv_ac_p + inv_ac_n

    # Contradictions & sequences
    ene_sup_spread = ene_po - sup_ac
    triangle_net = ene_po - sup_ac + inv_ac
    triangle_full = ene_po - sup_ac - 0.5 * inv_po + inv_ac - 0.5 * sup_po
    ene_sup_confirm = np.sign(ene_po) * np.sign(-sup_ac)
    ene_sup_clash = (((ene_po > 0) & (sup_ac > 0)) | ((ene_po < 0) & (sup_ac < 0))).astype(float)
    ene_inv_agree = np.sign(ene_po) * np.sign(-inv_po)
    ene_ac_po_clash = (((ene_ac_n > 0) & (ene_po > 0))).astype(float)  # rare neg evening vs pos morning
    inv_rare_minus_ene_rare = inv_ac_p - ene_ac_n
    core_open_signed_align = ene_po - sup_ac - inv_po + inv_ac
    open_core_disagree = np.where(open_core_cnt > 0, 1.0 - np.abs(core_open_signed_align) / (open_core_cnt + 1e-9), 0.0)
    prev_core_intra_rev = -(prev_ene_in + prev_sup_in + prev_inv_in)
    prev_core_intra_cnt = prev_ene_in_cnt + prev_sup_in_cnt + prev_inv_in_cnt
    # Note: surprise-adjusted prev intraday reversal (removes constant 82%/19% bias!)
    prev_core_intra_surp_rev = -prev_surp_in_core
    chain_24h = triangle_net + 0.5 * prev_core_intra_surp_rev
    all3_bull = ((ene_po > 0) & (sup_ac < 0) & ((inv_ac_p > 0) | (inv_po < 0))).astype(float)
    all3_bear = ((ene_po < 0) & (sup_ac > 0) & (inv_po > 0)).astype(float)

    df = pd.DataFrame({
        "date": pd.to_datetime(h_ts[0::12]).normalize(),
        "day_idx": np.arange(n_days),
        # --- SIMPLE baselines ---
        "s_open_news_cnt": open_cnt,
        "s_open_news_net": open_net,
        "s_open_news_str": open_str,
        "s_d_ret_prev1": d_ret_past1,
        "s_d_ret_prev5": d_ret_past5,
        "s_d_ret_prev20": d_ret_past20,
        "s_d_rv20_prev": rv20_prev,
        "s_d_vol_prev": d_vol_prev,
        # --- CORE category x window ---
        "cw_ene_po": ene_po,
        "cw_ene_po_pos": ene_po_p,
        "cw_ene_po_neg": ene_po_n,
        "cw_ene_ac": ene_ac,
        "cw_ene_ac_neg": ene_ac_n,
        "cw_sup_ac": sup_ac,
        "cw_sup_ac_pos": sup_ac_p,
        "cw_sup_ac_neg": sup_ac_n,
        "cw_sup_po": sup_po,
        "cw_sup_po_neg": sup_po_n,
        "cw_inv_po": inv_po,
        "cw_inv_po_pos": inv_po_p,
        "cw_inv_po_neg": inv_po_n,
        "cw_inv_ac": inv_ac,
        "cw_inv_ac_pos": inv_ac_p,
        # --- Secondary 6 categories (unit diagnostic only) ---
        "sec_trad_ac": sec_trad_ac,
        "sec_phys_po": sec_phys_po,
        "sec_geop_po": sec_geop_po,
        "sec_anal_ac": sec_anal_ac,
        "sec_anal_po": sec_anal_po,
        "sec_prod_po": sec_prod_po,
        "sec_macr_po": sec_macr_po,
        # --- LINKED real-world headline logic ---
        "lk_ene_sup_spread": ene_sup_spread,
        "lk_triangle_net": triangle_net,
        "lk_triangle_full": triangle_full,
        "lk_bull_tight_cnt": bull_tight,
        "lk_bear_glut_cnt": bear_glut,
        "lk_tight_minus_glut": tight_minus_glut,
        "lk_tight_imbalance": tight_imbalance,
        "lk_ene_sup_confirm": ene_sup_confirm,
        "lk_ene_sup_clash": ene_sup_clash,
        "lk_ene_inv_agree": ene_inv_agree,
        "lk_ene_ac_po_clash": ene_ac_po_clash,
        "lk_inv_rare_minus_ene_rare": inv_rare_minus_ene_rare,
        "lk_open_core_disagree": open_core_disagree,
        "lk_open_surprise_core": surp_open_core,
        "lk_open_surprise_all": surp_open_all,
        "lk_prev_intra_raw_rev": prev_core_intra_rev,
        "lk_prev_intra_cnt": prev_core_intra_cnt,
        "lk_prev_intra_surp_rev": prev_core_intra_surp_rev,
        "lk_chain_24h_core": chain_24h,
        "lk_all3_bull": all3_bull,
        "lk_all3_bear": all3_bear,
    })
    return df


def build_bar_features(h: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
    """One row per hourly bar, strictly causal at the CLOSE of bar t (trade at open of t+1).

    At index t:
      - Knows close[0..t], volume_lots[0..t], timestamp[0..t]
      - Knows news with tradable_from_bar <= timestamp[t]
      - Uses ZERO high/low/avg_spread_usd (100% live_safe=True)
    """
    n_bars = len(h)
    ts = h["timestamp"]
    hr = ts.dt.hour.values
    b_in_day = hr - 8  # 0..11
    close = h["close"].astype(float).values
    open_ = h["open"].astype(float).values
    vol = h["volume_lots"].astype(float).values
    lret = np.r_[np.nan, np.diff(np.log(close))]
    bar_ret = np.log(close / open_)

    max_ts = ts.iloc[-1]
    n_cut = n.loc[n["tradable_from_bar"] <= max_ts].copy()
    nf = _prepare_news_bar_table(h, n_cut)

    # Bar-level simple news
    s_cnt_b = _agg_vec(nf, n_bars, np.ones(len(nf), dtype=bool), None) if len(nf) else np.zeros(n_bars)
    s_net_b = _agg_vec(nf, n_bars, np.ones(len(nf), dtype=bool), "sgn") if len(nf) else np.zeros(n_bars)
    s_str_b = _agg_vec(nf, n_bars, np.ones(len(nf), dtype=bool), "wsgn") if len(nf) else np.zeros(n_bars)

    # Causal intraday cumulative news (resets at 08:00 each day)
    day_id = np.arange(n_bars) // 12
    s_net_day = pd.Series(s_net_b).groupby(day_id).cumsum().values
    s_cnt_day = pd.Series(s_cnt_b).groupby(day_id).cumsum().values
    s_str_day = pd.Series(s_str_b).groupby(day_id).cumsum().values

    # Expanding causal surprise (bar-level)
    surp_tot_b, surp_core_b, surp_acpo_b, surp_in_b = _expanding_cw_surprise(nf, n_bars, prior_strength=20.0)
    surp_in_core_b = surp_in_b["ENERGY_COSTS"] + surp_in_b["SUPPLY_DISRUPTION"] + surp_in_b["INVENTORIES"]
    surp_in_ene_b = surp_in_b["ENERGY_COSTS"]
    surp_in_sup_b = surp_in_b["SUPPLY_DISRUPTION"]
    surp_in_inv_b = surp_in_b["INVENTORIES"]

    # Day-opening core-3 signals broadcast forward to bars 0..11 of THAT day
    # (strictly known at 08:00 bar, so known at close of 08:00..19:00 too)
    def open_bcast(cat: str, win: str, sgn_val: int | None = None, col: str = "sgn") -> np.ndarray:
        v = np.zeros(n_bars, dtype=float)
        if len(nf) == 0:
            return v
        m = (nf["category"].values == cat) & (nf["window"].values == win)
        if sgn_val is not None:
            m &= (nf["sgn"].values == sgn_val)
        sub = nf.loc[m]
        if len(sub) == 0:
            return v
        vals = np.ones(len(sub), dtype=float) if col == "cnt" else sub[col].values
        np.add.at(v, sub["bar_idx"].values, vals)
        # Keep only 08:00 entries and forward-fill within each day
        d_mat = v.reshape(-1, 12) if n_bars % 12 == 0 else None
        if d_mat is not None:
            return np.repeat(d_mat[:, 0], 12)
        out = np.zeros(n_bars, dtype=float)
        cur = 0.0
        for i in range(n_bars):
            if b_in_day[i] == 0:
                cur = v[i]
            out[i] = cur
        return out

    # Note: handle arbitrary prefix length (not necessarily divisible by 12!) cleanly!
    def open_bcast_prefix_safe(cat: str, win: str, sgn_val: int | None = None, col: str = "sgn") -> np.ndarray:
        v = np.zeros(n_bars, dtype=float)
        if len(nf) > 0:
            m = (nf["category"].values == cat) & (nf["window"].values == win)
            if sgn_val is not None:
                m &= (nf["sgn"].values == sgn_val)
            sub = nf.loc[m]
            if len(sub) > 0:
                vals = np.ones(len(sub), dtype=float) if col == "cnt" else sub[col].values
                np.add.at(v, sub["bar_idx"].values, vals)
        out = np.zeros(n_bars, dtype=float)
        cur = 0.0
        for i in range(n_bars):
            if b_in_day[i] == 0:
                cur = v[i]
            out[i] = cur
        return out

    ene_po = open_bcast_prefix_safe("ENERGY_COSTS", "pre_open")
    ene_ac_n = open_bcast_prefix_safe("ENERGY_COSTS", "after_close", -1, "cnt")
    sup_ac = open_bcast_prefix_safe("SUPPLY_DISRUPTION", "after_close")
    sup_po = open_bcast_prefix_safe("SUPPLY_DISRUPTION", "pre_open")
    inv_po = open_bcast_prefix_safe("INVENTORIES", "pre_open")
    inv_ac = open_bcast_prefix_safe("INVENTORIES", "after_close")
    inv_ac_p = open_bcast_prefix_safe("INVENTORIES", "after_close", +1, "cnt")

    tri_open = ene_po - sup_ac + inv_ac
    tri_full = ene_po - sup_ac - 0.5 * inv_po + inv_ac - 0.5 * sup_po
    decay = np.exp(-b_in_day / 12.0)

    # Intraday rolling surprise (last 12 bars, causal)
    lk_in_surp_r12 = pd.Series(surp_in_core_b).rolling(12, min_periods=1).sum().values
    lk_in_ene_surp_r12 = pd.Series(surp_in_ene_b).rolling(12, min_periods=1).sum().values
    lk_in_sup_surp_r12 = pd.Series(surp_in_sup_b).rolling(12, min_periods=1).sum().values
    lk_in_inv_surp_r12 = pd.Series(surp_in_inv_b).rolling(12, min_periods=1).sum().values

    # Prefix-safe intraday raw signed flow (prior 12 bars rolling) for core 3
    def raw_in_series(cat: str) -> np.ndarray:
        if len(nf) == 0:
            return np.zeros(n_bars, dtype=float)
        m = (nf["category"].values == cat) & (nf["window"].values == "intraday")
        return _agg_vec(nf, n_bars, m, "sgn")

    raw_in_core_b = raw_in_series("ENERGY_COSTS") + raw_in_series("SUPPLY_DISRUPTION") + raw_in_series("INVENTORIES")
    lk_raw_in_core_r12 = pd.Series(raw_in_core_b).rolling(12, min_periods=1).sum().values

    # Morning cumulative price move (prefix-safe!)
    r08_bcast = np.zeros(n_bars, dtype=float)
    r08_10_bcast = np.zeros(n_bars, dtype=float)
    day_open_px = open_[0]
    cur_r08 = 0.0
    cur_r08_10 = 0.0
    for i in range(n_bars):
        bid = b_in_day[i]
        if bid == 0:
            day_open_px = open_[i]
            cur_r08 = bar_ret[i]
            cur_r08_10 = bar_ret[i]
        elif bid <= 2:
            cur_r08_10 = np.log(close[i] / day_open_px)
        r08_bcast[i] = cur_r08
        r08_10_bcast[i] = cur_r08_10

    # Price momentum & volatility (strictly causal)
    s_lret = pd.Series(lret)
    ret_1 = s_lret.values
    ret_3 = s_lret.rolling(3, min_periods=3).sum().values
    ret_6 = s_lret.rolling(6, min_periods=6).sum().values
    ret_12 = s_lret.rolling(12, min_periods=12).sum().values
    ret_24 = s_lret.rolling(24, min_periods=24).sum().values
    ret_60 = s_lret.rolling(60, min_periods=60).sum().values
    ret_120 = s_lret.rolling(120, min_periods=120).sum().values
    ret_240 = s_lret.rolling(240, min_periods=240).sum().values
    vol_60 = s_lret.rolling(60, min_periods=20).std().values
    vol_240 = s_lret.rolling(240, min_periods=60).std().values

    # Vol-scaled momentum & regime indicators
    vol_denom60 = np.where(vol_60 > 1e-9, vol_60, np.nan)
    vol_denom240 = np.where(vol_240 > 1e-9, vol_240, np.nan)
    rg_vmom_6 = ret_6 / (vol_denom60 * np.sqrt(6.0))
    rg_vmom_24 = ret_24 / (vol_denom240 * np.sqrt(24.0))
    rg_vmom_120 = ret_120 / (vol_denom240 * np.sqrt(120.0))
    rg_vol_ratio = vol_60 / vol_denom240
    # Causal 20d (240-bar) rolling autocorr of 3-bar returns (trend vs choppy regime)
    r3_s = pd.Series(ret_3)
    rg_ac3_240 = r3_s.rolling(240, min_periods=60).corr(r3_s.shift(3)).values

    # Causal volume relative to prior 20 observations of the SAME hour (no future!)
    s_vol = pd.Series(vol)
    vol_hr_mean = s_vol.groupby(hr).transform(lambda s: s.rolling(20, min_periods=5).mean().shift(1)).values
    vol_hr_std = s_vol.groupby(hr).transform(lambda s: s.rolling(20, min_periods=5).std().shift(1)).values
    vol_z_20d = (vol - vol_hr_mean) / np.where(vol_hr_std > 1e-9, vol_hr_std, np.nan)

    # AI_BOT_GUIDE indicators
    rsi_14 = _wilder_rsi(close, 14)
    macd_line = _ema_sma_seed(close, 12) - _ema_sma_seed(close, 26)
    macd_sig = _ema_sma_seed(macd_line, 9)
    macd_hist = macd_line - macd_sig

    # Headline x Price linkage
    lk_open_vs_in_div = np.sign(tri_open) * (-lk_in_surp_r12)
    rg_r08_x_tri = r08_bcast * tri_open
    lk_news_plus_mom = tri_open * decay + 0.5 * np.nan_to_num(rg_vmom_6, nan=0.0)

    df = pd.DataFrame({
        "timestamp": ts.values,
        "hour": hr,
        "b_in_day": b_in_day,
        # --- SIMPLE baselines ---
        "s_news_cnt_bar": s_cnt_b,
        "s_news_net_bar": s_net_b,
        "s_news_str_bar": s_str_b,
        "s_news_cnt_day": s_cnt_day,
        "s_news_net_day": s_net_day,
        "s_news_str_day": s_str_day,
        "s_ret_1": ret_1,
        "s_ret_3": ret_3,
        "s_ret_6": ret_6,
        "s_ret_12": ret_12,
        "s_ret_24": ret_24,
        "s_ret_60": ret_60,
        "s_ret_120": ret_120,
        "s_ret_240": ret_240,
        "s_vol_60": vol_60,
        "s_vol_240": vol_240,
        "s_rsi_14": rsi_14,
        "s_macd_hist": macd_hist,
        "s_vol_z_20d": vol_z_20d,
        # --- CORE opening & intraday news ---
        "cw_ene_po": ene_po,
        "cw_sup_ac": sup_ac,
        "cw_inv_po": inv_po,
        "cw_inv_ac": inv_ac,
        "cw_inv_ac_pos": inv_ac_p,
        "cw_ene_ac_neg": ene_ac_n,
        # --- LINKED real-world headline logic ---
        "lk_ene_sup_spread": ene_po - sup_ac,
        "lk_triangle_open": tri_open,
        "lk_triangle_decay": tri_open * decay,
        "lk_triangle_full": tri_full,
        "lk_triangle_full_decay": tri_full * decay,
        "lk_in_surp_core_r12": lk_in_surp_r12,
        "lk_in_surp_ene_r12": lk_in_ene_surp_r12,
        "lk_in_surp_sup_r12": lk_in_sup_surp_r12,
        "lk_in_surp_inv_r12": lk_in_inv_surp_r12,
        "lk_raw_in_core_r12_rev": -lk_raw_in_core_r12,
        "lk_open_vs_in_div": lk_open_vs_in_div,
        "lk_news_plus_mom": lk_news_plus_mom,
        "lk_surp_tot_bar": surp_tot_b,
        # --- PRICE_REGIME ---
        "rg_r08_open_ret": r08_bcast,
        "rg_r08_10_ret": r08_10_bcast,
        "rg_r08_x_tri": rg_r08_x_tri,
        "rg_vmom_6": rg_vmom_6,
        "rg_vmom_24": rg_vmom_24,
        "rg_vmom_120": rg_vmom_120,
        "rg_vol_ratio_60_240": rg_vol_ratio,
        "rg_ac3_240": rg_ac3_240,
        "rg_hour_sin": np.sin(2.0 * np.pi * b_in_day / 12.0),
        "rg_hour_cos": np.cos(2.0 * np.pi * b_in_day / 12.0),
    })
    return df
