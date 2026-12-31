import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
h = pd.read_csv(BASE / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).sort_values("timestamp").reset_index(drop=True)
n = pd.read_csv(BASE / "news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)

h["ret"] = h["close"] / h["open"] - 1.0
h["hour"] = h["timestamp"].dt.hour
h["date"] = h["timestamp"].dt.date
h["year"] = h["timestamp"].dt.year
h["bar_idx"] = np.arange(len(h))
ts_to_idx = dict(zip(h["timestamp"], h["bar_idx"]))
n["t_idx"] = n["tradable_from_bar"].map(ts_to_idx)
n_in = n.dropna(subset=["t_idx"]).copy()
n_in["t_idx"] = n_in["t_idx"].astype(int)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)

N = len(h)
opens = h["open"].values
closes = h["close"].values
hours = h["hour"].values
d_idx = np.where(hours == 8)[0]
n_days = len(d_idx)
dates = h.loc[d_idx, "date"].values
dows = pd.to_datetime(dates).dayofweek.values
years = h.loc[d_idx, "year"].values
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)

# Pre-08:00 ENE_pre_s per day
ene_pre = n_in[(n_in.category == "ENERGY_COSTS") & (n_in.window == "pre_open")]
ene_pre_s = ene_pre.groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).values
# Pre-08:00 I, M, P indicators (for optional online regime detector check!)
def get_ind(cat, win, sent):
    sw = n_in[(n_in.category == cat) & (n_in.window == win) & (n_in.sentiment == sent)]
    return (sw.groupby("d").size().reindex(range(n_days), fill_value=0).values >= 1).astype(int)
I_ind = get_ind("INVENTORIES", "pre_open", "negative")
M_ind = get_ind("MACRO", "pre_open", "negative")
P_ind = get_ind("PRODUCTION", "after_close", "positive")

# Daily open-to-close return & prev 19:00 return
rday = closes[d_idx + 11] / opens[d_idx] - 1.0
r19 = closes[d_idx + 11] / opens[d_idx + 11] - 1.0
r18 = closes[d_idx + 10] / opens[d_idx + 10] - 1.0
r17 = closes[d_idx + 9] / opens[d_idx + 9] - 1.0
# Rolling daily vol (past 40 days, shifted by 1 so causal)
dvol = pd.Series(rday).shift(1).rolling(40, min_periods=10).std().bfill().values
# Rolling 19:00 vol (past 60 days, shifted by 1)
r19vol = pd.Series(r19).shift(1).rolling(60, min_periods=10).std().bfill().values

def simulate(target_exp: np.ndarray, cost_bps_side: float = 2.5, start_bar: int = 0, end_bar: int | None = None,
             lot_size: int = 25, max_lots: int = 20, capital: float = 1_000_000.0):
    """Exact server rules simulation on hourly bars.
    target_exp[t] = desired exposure fraction [-1, +1] HELD DURING bar t (entered at open[t] == close[t-1]).
    """
    if end_bar is None:
        end_bar = N
    cash = capital
    pos = 0
    eq_prev = capital
    hr_rets = []
    completed = 0
    bars_held = 0
    trades_delta = 0
    fee = cost_bps_side / 10_000.0

    for t in range(start_bar, end_bar):
        p_open = opens[t]
        p_close = closes[t]
        frac = float(np.clip(target_exp[t], -1.0, 1.0))
        # Match client rounding: floor(|frac| * equity / (fill_price * 25))
        if abs(frac) < 1e-12:
            want_pos = 0
        else:
            fill_est = p_open * (1.0 + fee if frac > 0 else 1.0 - fee)
            lots = int(np.floor(abs(frac) * eq_prev / (fill_est * lot_size)))
            lots = min(lots, max_lots)
            want_pos = lots if frac > 0 else -lots

        delta = want_pos - pos
        if delta != 0:
            trades_delta += abs(delta)
            fill_p = p_open * (1.0 + fee if delta > 0 else 1.0 - fee)
            cash -= delta * lot_size * fill_p
            # completed trade tracking
            if pos != 0 and (want_pos == 0 or (pos > 0) != (want_pos > 0)):
                if bars_held >= 1:
                    completed += 1
                bars_held = 0
            elif pos == 0:
                bars_held = 0
            pos = want_pos

        if pos != 0:
            bars_held += 1

        eq_now = cash + pos * lot_size * p_close
        hr_rets.append(eq_now / eq_prev - 1.0)
        eq_prev = eq_now

    # Close open pos at end
    if pos != 0:
        fill_p = closes[end_bar - 1] * (1.0 - fee if pos > 0 else 1.0 + fee)
        cash += pos * lot_size * fill_p
        if bars_held >= 1:
            completed += 1
        eq_final = cash
        hr_rets[-1] = eq_final / (eq_prev - (0)) * (eq_prev / (eq_prev)) - 1.0  # approx; adjust last step
        # cleaner: track prev before last bar
        eq_prev_last = eq_prev / (1.0 + hr_rets[-1])
        hr_rets[-1] = eq_final / eq_prev_last - 1.0
    else:
        eq_final = eq_prev

    hr_rets = np.array(hr_rets)
    sd = np.std(hr_rets, ddof=1)
    sr_bar = np.mean(hr_rets) / sd if sd > 0 else 0.0
    sr_session = sr_bar * np.sqrt(2040)
    ret_pct = (eq_final / capital - 1.0) * 100.0
    return {"ret_pct": ret_pct, "sr": sr_session, "sr_ann": sr_bar * np.sqrt(252*12), "trades": completed, "turnover": trades_delta, "active": np.mean(target_exp[start_bar:end_bar] != 0)}

def build_signal(w_fri=0.0, w_d2=0.0, d2_mode="linear", d2_thr=0.0, d2_scale=0.015,
                 w_19=0.0, r19_thr=0.0045, r19_mode="binary", use_late3=False,
                 w_cyc=0.0, w_12=0.0, w_p60=0.0, w_bomb_online=0.0):
    exp = np.zeros(N)
    # Causal rolling SMA60 of daily open
    d_open = opens[d_idx]
    sma60 = pd.Series(d_open).rolling(60, min_periods=20).mean().values
    # Causal online bomb detector (only using PAST days < d!)
    bomb_on = False
    bomb_events = []  # (sign_match)

    for d in range(2, n_days):
        bi = d_idx[d]
        day_sig = 0.0
        # 1. Friday ENE_pre_s
        if w_fri != 0 and dows[d] == 4 and ene_pre_s[d] != 0:
            day_sig += w_fri * (-np.sign(ene_pre_s[d]))
        # 2. Daily lag-2 reversal (-rday[d-2])
        if w_d2 != 0:
            rp2 = rday[d - 2]
            if d2_mode == "binary":
                if abs(rp2) >= d2_thr:
                    day_sig += w_d2 * (-np.sign(rp2))
            elif d2_mode == "linear":
                if abs(rp2) >= d2_thr:
                    day_sig += w_d2 * np.clip(-rp2 / d2_scale, -1.0, 1.0)
            elif d2_mode == "z":
                z = rp2 / max(dvol[d], 0.005)
                if abs(z) >= d2_thr:
                    day_sig += w_d2 * np.clip(-z / d2_scale, -1.0, 1.0)
        # 3. Experimental 4-day cycle (for comparison only!)
        if w_cyc != 0 and d >= 12:
            c = (-rday[d-2] + rday[d-4] - rday[d-6] + rday[d-8] + rday[d-12]) / (5 * max(dvol[d], 0.008))
            day_sig += w_cyc * np.clip(c, -1.0, 1.0)
        # 4. Experimental L12 only
        if w_12 != 0 and d >= 12:
            day_sig += w_12 * np.clip(rday[d-12] / 0.015, -1.0, 1.0)
        # 5. Experimental SMA60 mean reversion
        if w_p60 != 0 and d >= 60:
            dev = (d_open[d] - sma60[d-1]) / sma60[d-1]
            day_sig += w_p60 * np.clip(-dev / 0.08, -1.0, 1.0)
        # 6. Online Mon/Wed/Fri bomb detector (strictly causal: uses ONLY days < d!)
        if w_bomb_online != 0 and d >= 30:
            # Look back at last 60 days (< d) for bomb signatures!
            lo = max(0, d - 60)
            b_scores = []
            for k in range(lo, d):
                if dows[k] == 0 and M_ind[k] == 0: b_scores.append(-rday[k])
                if dows[k] == 2 and P_ind[k] == 0: b_scores.append(-rday[k])
                if dows[k] == 4 and I_ind[k] == 0: b_scores.append(+rday[k])
            if len(b_scores) >= 4:
                arr = np.array(b_scores)
                # Require mean > 120 bps AND t > 3.5 AND hit > 0.80!
                t_b = arr.mean() / (arr.std(ddof=1) + 1e-9) * np.sqrt(len(arr))
                if arr.mean() > 0.012 and t_b > 3.5 and (arr > 0).mean() >= 0.80:
                    if dows[d] == 0: day_sig += w_bomb_online * (-1.0 if M_ind[d] == 0 else +0.2)
                    if dows[d] == 2: day_sig += w_bomb_online * (-1.0 if P_ind[d] == 0 else +0.2)
                    if dows[d] == 4: day_sig += w_bomb_online * (+1.0 if I_ind[d] == 0 else -0.2)

        exp[bi:bi + 12] = np.clip(day_sig, -1.0, 1.0)

        # 7. Overnight 19:00 -> 08:00 reversal (additive on bar 08:00 only!)
        if w_19 != 0:
            sig19 = (0.25*r17[d-1] + 0.5*r18[d-1] + 1.0*r19[d-1]) / 1.75 if use_late3 else r19[d-1]
            if r19_mode == "binary":
                if abs(sig19) >= r19_thr:
                    exp[bi] = np.clip(exp[bi] + w_19 * (-np.sign(sig19)), -1.0, 1.0)
            else:
                if abs(sig19) >= r19_thr:
                    exp[bi] = np.clip(exp[bi] + w_19 * np.clip(-sig19 / 0.006, -1.0, 1.0), -1.0, 1.0)
    return exp

# Evaluate strategies on: 2021-24, 2025-26, 2026, FULL, and rolling 170-day windows (step 20 days)!
i_2021 = int(np.where(h["year"].values >= 2021)[0][0])
i_2025 = int(np.where(h["year"].values >= 2025)[0][0])
i_2026 = int(np.where(h["year"].values >= 2026)[0][0])

def eval_strat(name, exp, cost=2.5):
    r_21 = simulate(exp, cost, i_2021, i_2025)
    r_25 = simulate(exp, cost, i_2025, N)
    r_26 = simulate(exp, cost, i_2026, N)
    r_all = simulate(exp, cost, i_2021, N)
    # Rolling 170-day (2040-bar) windows across ALL 2021-26 (step = 10 days = 120 bars)
    w_srs, w_srs_25 = [], []
    for s in range(i_2021, N - 2040 + 1, 120):
        res = simulate(exp, cost, s, s + 2040)
        w_srs.append(res["sr"])
        if s >= i_2025 - 120:
            w_srs_25.append(res["sr"])
    w_srs = np.array(w_srs)
    pct_pos = (w_srs > 0).mean() * 100
    print(f"{name:34s} | 21-24:{r_21['sr']:+5.2f}({r_21['ret_pct']:+5.1f}%) | 25-26:{r_25['sr']:+5.2f}({r_25['ret_pct']:+5.1f}%) | 26:{r_26['sr']:+5.2f} | ALL:{r_all['sr']:+5.2f}({r_all['ret_pct']:+5.1f}%,T={r_all['trades']:4d}) | 170d med={np.median(w_srs):+5.2f} p10={np.percentile(w_srs,10):+5.2f} pos={pct_pos:4.0f}%")

print("=== EXACT SERVER-RULES BACKTEST (2.5 bps/side, integer 25t lots, <=20 lots, <=100% cap) ===")
configs = [
    ("A1: FRI ENE_pre_s (100%)",            dict(w_fri=1.0)),
    ("B1: r_d2 binary (100%, thr=0)",       dict(w_d2=1.0, d2_mode="binary", d2_thr=0.0)),
    ("B2: r_d2 binary (100%, thr=40bp)",    dict(w_d2=1.0, d2_mode="binary", d2_thr=0.004)),
    ("B3: r_d2 linear (sc=150bp, thr=0)",   dict(w_d2=1.0, d2_mode="linear", d2_scale=0.015)),
    ("B4: r_d2 linear (sc=150bp, thr=40bp)",dict(w_d2=1.0, d2_mode="linear", d2_scale=0.015, d2_thr=0.004)),
    ("B5: r_d2 linear (sc=120bp, thr=30bp)",dict(w_d2=1.0, d2_mode="linear", d2_scale=0.012, d2_thr=0.003)),
    ("B6: r_d2 z (sc=1.0, thr=0.3)",        dict(w_d2=1.0, d2_mode="z", d2_scale=1.0, d2_thr=0.3)),
    ("C1: 19->08 rev (thr=0)",              dict(w_19=1.0, r19_thr=0.0)),
    ("C2: 19->08 rev (thr=40bp)",           dict(w_19=1.0, r19_thr=0.004)),
    ("C3: 19->08 rev (thr=50bp)",           dict(w_19=1.0, r19_thr=0.005)),
    ("C4: late3->08 rev (thr=35bp)",        dict(w_19=1.0, r19_thr=0.0035, use_late3=True)),
    ("AB1: FRI 1.0 + d2_lin 0.5",           dict(w_fri=1.0, w_d2=0.5, d2_mode="linear", d2_scale=0.015)),
    ("AB2: FRI 1.0 + d2_lin 0.4(thr=30)",   dict(w_fri=1.0, w_d2=0.4, d2_mode="linear", d2_scale=0.015, d2_thr=0.003)),
    ("AB3: FRI 1.0 + d2_lin 0.3",           dict(w_fri=1.0, w_d2=0.3, d2_mode="linear", d2_scale=0.015)),
    ("AB4: FRI 1.0 + d2_bin 0.4(thr=40)",   dict(w_fri=1.0, w_d2=0.4, d2_mode="binary", d2_thr=0.004)),
    ("AB5: FRI 0.8 + d2_lin 0.4",           dict(w_fri=0.8, w_d2=0.4, d2_mode="linear", d2_scale=0.015)),
    ("AB6: FRI 1.0 + d2_z 0.4(thr=0.3)",    dict(w_fri=1.0, w_d2=0.4, d2_mode="z", d2_scale=1.0, d2_thr=0.3)),
    ("ABC1: FRI 1.0 + d2_l 0.4 + 19(.5,45)",dict(w_fri=1.0, w_d2=0.4, d2_mode="linear", d2_scale=0.015, w_19=0.5, r19_thr=0.0045)),
    ("ABC2: FRI 1.0 + d2_l 0.5 + 19(.6,50)",dict(w_fri=1.0, w_d2=0.5, d2_mode="linear", d2_scale=0.015, w_19=0.6, r19_thr=0.005)),
    ("ABC3: FRI 1.0 + d2_l 0.4 + 19(.4,40)",dict(w_fri=1.0, w_d2=0.4, d2_mode="linear", d2_scale=0.015, w_19=0.4, r19_thr=0.004)),
    ("ABC4: FRI 1.0 + d2_l 0.4 + 19(1.0,50)",dict(w_fri=1.0, w_d2=0.4, d2_mode="linear", d2_scale=0.015, w_19=1.0, r19_thr=0.005)),
    ("ABC5: FRI 1.0 + d2_l 0.4 + l3(.6,35)",dict(w_fri=1.0, w_d2=0.4, d2_mode="linear", d2_scale=0.015, w_19=0.6, r19_thr=0.0035, use_late3=True)),
    ("ABC+B: + online_bomb(1.0)",           dict(w_fri=1.0, w_d2=0.4, d2_mode="linear", d2_scale=0.015, w_19=0.6, r19_thr=0.005, w_bomb_online=1.0)),
    ("EXP_cyc: 4d_cyc(1.0)",                dict(w_cyc=1.0)),
    ("EXP_L12: L12(1.0)",                   dict(w_12=1.0)),
    ("EXP_p60: SMA60(1.0)",                 dict(w_p60=1.0)),
    ("ABC+p60: ABC2 + p60(0.25)",           dict(w_fri=1.0, w_d2=0.5, d2_mode="linear", d2_scale=0.015, w_19=0.6, r19_thr=0.005, w_p60=0.25)),
]
for nm, kw in configs:
    eval_strat(nm, build_signal(**kw), cost=2.5)

print("\n=== STRESS TEST: 5.0 bps/side (2x COST!) ===")
for nm, kw in [
    ("A1: FRI ENE_pre_s (100%)",            dict(w_fri=1.0)),
    ("AB1: FRI 1.0 + d2_lin 0.5",           dict(w_fri=1.0, w_d2=0.5, d2_mode="linear", d2_scale=0.015)),
    ("AB2: FRI 1.0 + d2_lin 0.4(thr=30)",   dict(w_fri=1.0, w_d2=0.4, d2_mode="linear", d2_scale=0.015, d2_thr=0.003)),
    ("ABC2: FRI 1.0 + d2_l 0.5 + 19(.6,50)",dict(w_fri=1.0, w_d2=0.5, d2_mode="linear", d2_scale=0.015, w_19=0.6, r19_thr=0.005)),
    ("ABC4: FRI 1.0 + d2_l 0.4 + 19(1.0,50)",dict(w_fri=1.0, w_d2=0.4, d2_mode="linear", d2_scale=0.015, w_19=1.0, r19_thr=0.005)),
    ("ABC+B: + online_bomb(1.0)",           dict(w_fri=1.0, w_d2=0.4, d2_mode="linear", d2_scale=0.015, w_19=0.6, r19_thr=0.005, w_bomb_online=1.0)),
]:
    eval_strat(nm, build_signal(**kw), cost=5.0)
