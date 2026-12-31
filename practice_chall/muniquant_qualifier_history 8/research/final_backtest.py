import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "research"

h = pd.read_csv(BASE / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).sort_values("timestamp").reset_index(drop=True)
n = pd.read_csv(BASE / "news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)

h["ret"] = h["close"] / h["open"] - 1.0
h["hour"] = h["timestamp"].dt.hour
h["date"] = h["timestamp"].dt.date
h["year"] = h["timestamp"].dt.year
h["hy"] = h["year"].astype(str) + np.where(h["timestamp"].dt.month <= 6, "H1", "H2")
h["bar_idx"] = np.arange(len(h))
ts_to_idx = dict(zip(h["timestamp"], h["bar_idx"]))
n["t_idx"] = n["tradable_from_bar"].map(ts_to_idx)
n_in = n.dropna(subset=["t_idx"]).copy()
n_in["t_idx"] = n_in["t_idx"].astype(int)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)

N = len(h)
opens, closes, rets, hours = h["open"].values, h["close"].values, h["ret"].values, h["hour"].values
d_idx = np.where(hours == 8)[0]
n_days = len(d_idx)
dates = h.loc[d_idx, "date"].values
dows = pd.to_datetime(dates).dayofweek.values
years = h.loc[d_idx, "year"].values
hys = h.loc[d_idx, "hy"].values
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)

d_open, d_close = opens[d_idx], closes[d_idx + 11]
rday = d_close / d_open - 1.0
r19 = closes[d_idx + 11] / opens[d_idx + 11] - 1.0
r18 = closes[d_idx + 10] / opens[d_idx + 10] - 1.0
r17 = closes[d_idx + 9] / opens[d_idx + 9] - 1.0

ene_pre = n_in[(n_in.category == "ENERGY_COSTS") & (n_in.window == "pre_open")]
ene_pre_s = ene_pre.groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).values
def get_ind(cat, win, sent):
    sw = n_in[(n_in.category == cat) & (n_in.window == win) & (n_in.sentiment == sent)]
    return (sw.groupby("d").size().reindex(range(n_days), fill_value=0).values >= 1).astype(int)
I_ind = get_ind("INVENTORIES", "pre_open", "negative")
M_ind = get_ind("MACRO", "pre_open", "negative")
P_ind = get_ind("PRODUCTION", "after_close", "positive")

# 1. Quick check: rday ACF lags 1..6 by half-year/year, AND Tr12/26 on 21-24 non-bomb days, AND FRI 08:00->10:00!
m21 = (years >= 2021) & (years <= 2024)
rday_res = rday.copy()
for mask in [
    m21 & (dows == 0) & (M_ind == 0), m21 & (dows == 0) & (M_ind == 1),
    m21 & (dows == 2) & (P_ind == 0), m21 & (dows == 2) & (P_ind == 1),
    m21 & (dows == 4) & (I_ind == 0), m21 & (dows == 4) & (I_ind == 1),
]:
    rday_res[mask] = rday[mask] - rday[mask].mean()

print("=== 1. DAILY ACF LAGS 1..5 (2021-24 resid vs 2025 vs 2026 vs 2026H2) ===")
for lag in range(1, 6):
    rl = np.r_[[np.nan]*lag, rday[:-lag]]
    rlr = np.r_[[np.nan]*lag, rday_res[:-lag]]
    def cr(m, x, y):
        v = m & np.isfinite(x)
        return np.corrcoef(x[v], y[v])[0, 1]
    print(f"  lag {lag}: 21-24_raw={cr(m21,rl,rday):+.3f} 21-24_res={cr(m21,rlr,rday_res):+.3f} | "
          f"25={cr(years==2025,rl,rday):+.3f} 26={cr(years==2026,rl,rday):+.3f} "
          f"26H1={cr(hys=='2026H1',rl,rday):+.3f} 26H2={cr(hys=='2026H2',rl,rday):+.3f}")

print("\n=== 2. FRI ENE_pre_s HOURLY ENTRY PROFILE (08, 09, 10, 11 -> 20:00, and each hour) ===")
fri_act = (dows == 4) & (ene_pre_s != 0)
for j in range(12):
    r_j = closes[d_idx + j] / opens[d_idx + j] - 1.0
    r_jr = r_j.copy()
    for bs in [0, 1]:
        mm = m21 & (dows == 4) & (I_ind == bs)
        r_jr[mm] = r_j[mm] - r_j[mm].mean()
    s21 = (-np.sign(ene_pre_s[m21 & fri_act]) * r_jr[m21 & fri_act]).mean() * 1e4
    s25 = (-np.sign(ene_pre_s[(years>=2025) & fri_act]) * r_j[(years>=2025) & fri_act]).mean() * 1e4
    # cumulative from hour j to 20:00
    rc = d_close / opens[d_idx + j] - 1.0
    rcr = rc.copy()
    for bs in [0, 1]:
        mm = m21 & (dows == 4) & (I_ind == bs)
        rcr[mm] = rc[mm] - rc[mm].mean()
    c_all = (-np.sign(ene_pre_s[(years>=2021)&fri_act]) * rcr[(years>=2021)&fri_act])
    c_25 = (-np.sign(ene_pre_s[(years>=2025)&fri_act]) * rc[(years>=2025)&fri_act])
    t_all = c_all.mean() / c_all.std(ddof=1) * np.sqrt(len(c_all))
    print(f"  hr {8+j:02d}:00 | bar_mean 21-24r={s21:+5.1f}bp 25-26={s25:+5.1f}bp | hold {8+j:02d}->20:00 ALL={c_all.mean()*1e4:+5.1f}bp(sd={c_all.std()*1e4:.0f},t={t_all:+.2f}) 25-26={c_25.mean()*1e4:+5.1f}bp")

# 3. Check 21-24 non-bomb Tr12/26 vs Inv20/60 vs Inv24/60!
is_bomb_day = ((dows == 0) & (M_ind == 0)) | ((dows == 2) & (P_ind == 0)) | ((dows == 4) & (I_ind == 0))
bar_day = np.array([idx_to_day[i] for i in range(N)])
cs = pd.Series(closes)
p_inv2060 = np.r_[0.0, np.nan_to_num((-np.sign(cs.rolling(20).mean() - cs.rolling(60).mean())).values[:-1].copy(), nan=0.0)]
p_inv2460 = np.r_[0.0, np.nan_to_num((-np.sign(cs.rolling(24).mean() - cs.rolling(60).mean())).values[:-1].copy(), nan=0.0)]
p_tr1226  = np.r_[0.0, np.nan_to_num((np.sign(cs.rolling(12).mean() - cs.rolling(26).mean())).values[:-1].copy(), nan=0.0)]

# Check Inv20/60 and Inv24/60 strictly excluding bomb days in 21-24
print("\n=== 3. HOURLY SMA ON 2021-24 NON-BOMB DAYS (clean regime) ===")
clean_m = (h["year"].values >= 2021) & (h["year"].values <= 2024) & (~is_bomb_day[bar_day])
for nm, p in [("Inv20/60", p_inv2060), ("Inv24/60", p_inv2460), ("Tr12/26", p_tr1226)]:
    g = p[clean_m] * rets[clean_m]
    print(f"  {nm:10s}: non-bomb 21-24 gross SR = {g.mean()/g.std(ddof=1)*np.sqrt(2040):+.2f}")

# 4. Exact server-rules simulator
i_21 = int(np.where(h["year"].values >= 2021)[0][0])
i_25 = int(np.where(h["year"].values >= 2025)[0][0])
i_26 = int(np.where(h["year"].values >= 2026)[0][0])
i_26h2 = int(np.where(h["hy"].values == "2026H2")[0][0])

def simulate(target_exp: np.ndarray, cost_bps_side: float = 2.5, start_bar: int = 0, end_bar: int | None = None,
             lot_size: int = 25, max_lots: int = 20, capital: float = 1_000_000.0):
    if end_bar is None: end_bar = N
    cash, pos, eq_prev = capital, 0, capital
    hr_rets = np.empty(end_bar - start_bar)
    completed = 0
    bars_held = 0
    win_trades = 0
    entry_eq = capital
    fee = cost_bps_side / 10_000.0
    for k, t in enumerate(range(start_bar, end_bar)):
        p_open, p_close = opens[t], closes[t]
        frac = float(np.clip(target_exp[t], -1.0, 1.0))
        if abs(frac) < 1e-12:
            want_pos = 0
        else:
            fill_est = p_open * (1.0 + fee if frac > 0 else 1.0 - fee)
            lots = min(int(np.floor(abs(frac) * eq_prev / (fill_est * lot_size))), max_lots)
            want_pos = lots if frac > 0 else -lots
        delta = want_pos - pos
        if delta != 0:
            fill_p = p_open * (1.0 + fee if delta > 0 else 1.0 - fee)
            cash -= delta * lot_size * fill_p
            if pos != 0 and (want_pos == 0 or (pos > 0) != (want_pos > 0)):
                if bars_held >= 1:
                    completed += 1
                    eq_at_flip = cash + want_pos * lot_size * p_open
                    if eq_at_flip > entry_eq: win_trades += 1
                bars_held = 0
                entry_eq = cash + want_pos * lot_size * p_open
            elif pos == 0:
                bars_held = 0
                entry_eq = eq_prev
            pos = want_pos
        if pos != 0: bars_held += 1
        eq_now = cash + pos * lot_size * p_close
        hr_rets[k] = eq_now / eq_prev - 1.0
        eq_prev = eq_now
    if pos != 0:
        fill_p = closes[end_bar - 1] * (1.0 - fee if pos > 0 else 1.0 + fee)
        cash += pos * lot_size * fill_p
        if bars_held >= 1:
            completed += 1
            if cash > entry_eq: win_trades += 1
        eq_prev_last = eq_prev / (1.0 + hr_rets[-1])
        hr_rets[-1] = cash / eq_prev_last - 1.0
        eq_final = cash
    else:
        eq_final = eq_prev
    sd = np.std(hr_rets, ddof=1)
    sr = float(np.mean(hr_rets) / sd * np.sqrt(2040)) if sd > 0 else 0.0
    eq_curve = np.cumprod(1.0 + hr_rets)
    peak = np.maximum.accumulate(eq_curve)
    mdd = float((eq_curve / peak - 1.0).min() * 100.0)
    return {
        "sr": sr, "ret_pct": (eq_final / capital - 1.0) * 100.0,
        "trades": completed, "hit": (win_trades / completed * 100.0) if completed else 0.0,
        "mdd": mdd, "hr": hr_rets,
    }

def build_strat(w_fri=1.0, fri_start_h=2, w_d2=0.35, d2_kind="bin", d2_scale=0.015,
                w_l3=0.60, l3_thr=0.0035, w_sma=0.30, sma_w=60, sma_sc=0.08,
                w_inv=0.0, inv_f=24, inv_s=60, w_tr=0.0,
                use_bomb=True, bomb_t=4.0, bomb_non=0.2):
    exp = np.zeros(N)
    ma_d = pd.Series(d_open).rolling(sma_w, min_periods=max(20, sma_w//2)).mean().values
    p_inv = np.r_[0.0, np.nan_to_num((-np.sign(cs.rolling(inv_f).mean() - cs.rolling(inv_s).mean())).values[:-1].copy(), nan=0.0)] if w_inv != 0 else np.zeros(N)
    p_tr = p_tr1226 if w_tr != 0 else np.zeros(N)
    for d in range(2, n_days):
        bi = d_idx[d]
        base = 0.0
        if w_d2 != 0:
            rp2 = rday[d - 2]
            if d2_kind == "bin":
                base += w_d2 * (-1.0 if rp2 > 0 else (1.0 if rp2 < 0 else 0.0))
            else:
                base += w_d2 * np.clip(-rp2 / d2_scale, -1.0, 1.0)
        if w_sma != 0 and d >= sma_w:
            dev = (d_open[d] - ma_d[d-1]) / ma_d[d-1]
            base += w_sma * np.clip(-dev / sma_sc, -1.0, 1.0)
        if use_bomb and d >= 30:
            lo = max(0, d - 60)
            sc = []
            for k in range(lo, d):
                if dows[k] == 0 and M_ind[k] == 0: sc.append(-rday[k])
                elif dows[k] == 2 and P_ind[k] == 0: sc.append(-rday[k])
                elif dows[k] == 4 and I_ind[k] == 0: sc.append(+rday[k])
            if len(sc) >= 4:
                a = np.array(sc)
                t_b = a.mean() / (a.std(ddof=1) + 1e-9) * np.sqrt(len(a))
                if a.mean() > 0.012 and t_b > bomb_t and (a > 0).mean() >= 0.80:
                    if dows[d] == 0: base += (-1.0 if M_ind[d] == 0 else bomb_non)
                    elif dows[d] == 2: base += (-1.0 if P_ind[d] == 0 else bomb_non)
                    elif dows[d] == 4: base += (+1.0 if I_ind[d] == 0 else -bomb_non)
        s_fri = w_fri * (-1.0 if ene_pre_s[d] > 0 else (1.0 if ene_pre_s[d] < 0 else 0.0)) if (w_fri != 0 and dows[d] == 4 and ene_pre_s[d] != 0) else 0.0
        l3 = (0.25*r17[d-1] + 0.5*r18[d-1] + 1.0*r19[d-1]) / 1.75
        s_l3 = w_l3 * (-1.0 if l3 > 0 else 1.0) if (w_l3 != 0 and abs(l3) >= l3_thr) else 0.0
        for j in range(12):
            tot = base + (s_fri if j >= fri_start_h else 0.0) + (s_l3 if j == 0 else 0.0) + w_inv * p_inv[bi + j] + w_tr * p_tr[bi + j]
            exp[bi + j] = np.clip(tot, -1.0, 1.0)
    return exp

cands = [
    ("v1 LIVE (lin.4,F8,l3=.6,B3.5)",        build_strat(1.0, 0, 0.40, "lin", 0.015, 0.60, 0.0035, 0.0, 60, 0.08, 0.0, 24, 60, 0.0, True, 3.5)),
    ("v2h (bin.35,F10,l3=.8,S60=.25,B3.8)",  build_strat(1.0, 2, 0.35, "bin", 0.015, 0.80, 0.0035, 0.25, 60, 0.08, 0.0, 24, 60, 0.0, True, 3.8)),
    ("v2k (bin.35,F10,l3=.6,S60=.30,B3.8)",  build_strat(1.0, 2, 0.35, "bin", 0.015, 0.60, 0.0035, 0.30, 60, 0.08, 0.0, 24, 60, 0.0, True, 3.8)),
    ("v2i (bin.40,F10,l3=.6,S60=.30,B4.0)",  build_strat(1.0, 2, 0.40, "bin", 0.015, 0.60, 0.0035, 0.30, 60, 0.08, 0.0, 24, 60, 0.0, True, 4.0)),
    ("v2m (bin.35,F10,l3=.8,S80=.25,B4.0)",  build_strat(1.0, 2, 0.35, "bin", 0.015, 0.80, 0.0035, 0.25, 80, 0.08, 0.0, 24, 60, 0.0, True, 4.0)),
    ("v2n (bin.35,F10,l3=.8,S60=.25,B4.0)",  build_strat(1.0, 2, 0.35, "bin", 0.015, 0.80, 0.0035, 0.25, 60, 0.08, 0.0, 24, 60, 0.0, True, 4.0)),
    ("v3a: v2n + Inv20/60(.20)",             build_strat(1.0, 2, 0.35, "bin", 0.015, 0.80, 0.0035, 0.25, 60, 0.08, 0.20, 20, 60, 0.0, True, 4.0)),
    ("v3b: v2n + Inv24/60(.20)",             build_strat(1.0, 2, 0.35, "bin", 0.015, 0.80, 0.0035, 0.25, 60, 0.08, 0.20, 24, 60, 0.0, True, 4.0)),
    ("v3c: bin.25+S60(.25)+Inv20/60(.25)",   build_strat(1.0, 2, 0.25, "bin", 0.015, 0.80, 0.0035, 0.25, 60, 0.08, 0.25, 20, 60, 0.0, True, 4.0)),
    ("v3d: bin.25+S60(.25)+Inv24/60(.25)",   build_strat(1.0, 2, 0.25, "bin", 0.015, 0.80, 0.0035, 0.25, 60, 0.08, 0.25, 24, 60, 0.0, True, 4.0)),
    ("v3e: v2n + Inv24/60(.30)",             build_strat(1.0, 2, 0.35, "bin", 0.015, 0.80, 0.0035, 0.25, 60, 0.08, 0.30, 24, 60, 0.0, True, 4.0)),
    ("v3f: bin.30+S80(.30)+Inv24/60(.20)",   build_strat(1.0, 2, 0.30, "bin", 0.015, 0.80, 0.0035, 0.30, 80, 0.08, 0.20, 24, 60, 0.0, True, 4.0)),
    ("v3g: bin.30+S80(.25)+Inv20/60(.20)",   build_strat(1.0, 2, 0.30, "bin", 0.015, 0.80, 0.0035, 0.25, 80, 0.08, 0.20, 20, 60, 0.0, True, 4.0)),
    ("v3h: v3b NO B",                        build_strat(1.0, 2, 0.35, "bin", 0.015, 0.80, 0.0035, 0.25, 60, 0.08, 0.20, 24, 60, 0.0, False, 4.0)),
    ("v3i: v2n NO B",                        build_strat(1.0, 2, 0.35, "bin", 0.015, 0.80, 0.0035, 0.25, 60, 0.08, 0.0, 24, 60, 0.0, False, 4.0)),
    ("v3j: v2n + Inv20/60(.20) F8",          build_strat(1.0, 0, 0.35, "bin", 0.015, 0.80, 0.0035, 0.25, 60, 0.08, 0.20, 20, 60, 0.0, True, 4.0)),
    ("v3k: v3b + Tr12/26(.15) [test]",       build_strat(1.0, 2, 0.35, "bin", 0.015, 0.80, 0.0035, 0.25, 60, 0.08, 0.20, 24, 60, 0.15, True, 4.0)),
]

print("\n=== 4. EXACT SERVER-RULES BACKTEST COMPARISON (2.5 bps/side + 5.0 bps/side stress) ===")
stored = {}
for nm, e in cands:
    r21 = simulate(e, 2.5, i_21, i_25)
    r25 = simulate(e, 2.5, i_25, N)
    r25o = simulate(e, 2.5, i_25, i_26)
    r26 = simulate(e, 2.5, i_26, N)
    r26h2 = simulate(e, 2.5, i_26h2, N)
    rall = simulate(e, 2.5, i_21, N)
    r25_2x = simulate(e, 5.0, i_25, N)
    rall_2x = simulate(e, 5.0, i_21, N)
    ws = np.array([simulate(e, 2.5, s, s+2040) for s in range(i_21, N-2040+1, 120)])
    wsr = np.array([x["sr"] for x in ws])
    wtr = np.array([x["trades"] for x in ws])
    stored[nm] = (e, rall, r25, wsr)
    print(f"{nm:36s} | 21-24:{r21['sr']:+5.2f} | 25:{r25o['sr']:+5.2f} 26:{r26['sr']:+5.2f} 26H2:{r26h2['sr']:+5.2f} | "
          f"25-26:{r25['sr']:+5.2f}({r25['ret_pct']:+5.1f}%,dd={r25['mdd']:+5.1f}%) | ALL:{rall['sr']:+5.2f} | "
          f"med={np.median(wsr):+5.2f} p10={np.percentile(wsr,10):+5.2f} min={wsr.min():+5.2f} pos={100*(wsr>0).mean():3.0f}% mTr={wtr.min():3d} | "
          f"2x:{r25_2x['sr']:+5.2f}/{rall_2x['sr']:+5.2f}")

# 5. Year-by-year breakdown for top 4 candidates
print("\n=== 5. YEAR-BY-YEAR SHARPE, RETURN, TRADES, HIT RATE (2.5 bps/side) ===")
top_names = [
    "v1 LIVE (lin.4,F8,l3=.6,B3.5)",
    "v2n (bin.35,F10,l3=.8,S60=.25,B4.0)",
    "v2m (bin.35,F10,l3=.8,S80=.25,B4.0)",
    "v3b: v2n + Inv24/60(.20)",
    "v3f: bin.30+S80(.30)+Inv24/60(.20)",
    "v3g: bin.30+S80(.25)+Inv20/60(.20)",
    "v3k: v3b + Tr12/26(.15) [test]",
]
for nm in top_names:
    e = stored[nm][0]
    parts = []
    for yr in range(2021, 2027):
        idx = np.where(h["year"].values == yr)[0]
        ry = simulate(e, 2.5, int(idx[0]), int(idx[-1]) + 1)
        parts.append(f"{yr}:{ry['sr']:+4.2f}")
    rall = stored[nm][1]; r25 = stored[nm][2]
    print(f"  {nm:36s} | " + " ".join(parts) + f" | 25-26:{r25['trades']}tr/{r25['hit']:.0f}% ALL:{rall['trades']}tr/{rall['hit']:.0f}%")

# 6. Check Day 0 (2026-12-23, Wed) state & exposure for top candidates!
print("\n=== 6. DAY 0 (2026-12-23, Wed) SIGNAL BREAKDOWN ===")
last_d = n_days - 1
print(f"  Last closed day: {dates[last_d]} ({['Mon','Tue','Wed','Thu','Fri'][dows[last_d]]}) rday={rday[last_d]*1e4:+.1f}bp r17={r17[last_d]*1e4:+.1f} r18={r18[last_d]*1e4:+.1f} r19={r19[last_d]*1e4:+.1f}")
l3_0 = (0.25*r17[last_d] + 0.5*r18[last_d] + 1.0*r19[last_d]) / 1.75
print(f"  d-2 ({dates[last_d-1]}): rday={rday[last_d-1]*1e4:+.1f}bp | late3={l3_0*1e4:+.1f}bp")
for W in [60, 80, 100]:
    ma = d_open[last_d+1-W:last_d+1].mean()
    dev = (d_close[last_d] - ma) / ma
    print(f"  SMA{W:3d}={ma:.2f}, last_close={d_close[last_d]:.2f}, dev={dev*100:+.2f}%, clip(-dev/0.08)={np.clip(-dev/0.08,-1,1):+.3f}")
print(f"  Inv SMA(20/60) at last close: sma20={closes[-20:].mean():.2f} sma60={closes[-60:].mean():.2f} -> {-np.sign(closes[-20:].mean()-closes[-60:].mean()):+.0f}")
print(f"  Inv SMA(24/60) at last close: sma24={closes[-24:].mean():.2f} sma60={closes[-60:].mean():.2f} -> {-np.sign(closes[-24:].mean()-closes[-60:].mean()):+.0f}")

# 7. Plot equity curve & rolling 170d Sharpe comparison
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
for lbl, nm in [
    ("v1 LIVE", "v1 LIVE (lin.4,F8,l3=.6,B3.5)"),
    ("v2n (bin+F10+l3+S60+B4.0)", "v2n (bin.35,F10,l3=.8,S60=.25,B4.0)"),
    ("v3b (+Inv24/60 .20)", "v3b: v2n + Inv24/60(.20)"),
    ("v3f (S80+Inv24/60 .20)", "v3f: bin.30+S80(.30)+Inv24/60(.20)"),
]:
    _, rall, r25, wsr = stored[nm]
    eq = np.cumprod(1.0 + rall["hr"])
    axes[0].plot(h["timestamp"].values[i_21:], eq, lw=1.15, label=f"{lbl} (ALL={rall['sr']:.2f}, 25-26={r25['sr']:.2f})")
    axes[1].plot(wsr, lw=1.2, label=f"{lbl} (med={np.median(wsr):.2f}, p10={np.percentile(wsr,10):.2f})")
axes[0].set_yscale("log"); axes[0].axvline(pd.Timestamp("2025-01-01"), color="r", ls="--", lw=0.8)
axes[0].set_title("Cumulative Equity (Log, Exact Costs & Lots, 2.5 bps/side)")
axes[0].legend(fontsize=7.5)
axes[1].axhline(0, color="k", lw=0.7)
axes[1].set_title("Rolling 170-Day Session Sharpe (step=10d)")
axes[1].legend(fontsize=7.5)
plt.tight_layout()
plt.savefig(OUT / "final_portfolio_comparison.png", dpi=140)
print(f"\nSaved {OUT / 'final_portfolio_comparison.png'}")
