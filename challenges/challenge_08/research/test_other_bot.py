import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from collections import deque

BASE = Path(__file__).resolve().parent.parent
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
opens, closes, hours = h["open"].values, h["close"].values, h["hour"].values
d_idx = np.where(hours == 8)[0]
n_days = len(d_idx)
dows = pd.to_datetime(h.loc[d_idx, "timestamp"]).dt.dayofweek.values
years = h.loc[d_idx, "year"].values
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)
d_open, d_close = opens[d_idx], closes[d_idx + 11]
rday = d_close / d_open - 1.0
r19 = closes[d_idx + 11] / opens[d_idx + 11] - 1.0
r18 = closes[d_idx + 10] / opens[d_idx + 10] - 1.0
r17 = closes[d_idx + 9] / opens[d_idx + 9] - 1.0

def get_ind(cat, win, sent):
    sw = n_in[(n_in.category == cat) & (n_in.window == win) & (n_in.sentiment == sent)]
    return (sw.groupby("d").size().reindex(range(n_days), fill_value=0).values >= 1).astype(int)
I_ind = get_ind("INVENTORIES", "pre_open", "negative")
M_ind = get_ind("MACRO", "pre_open", "negative")
P_ind = get_ind("PRODUCTION", "after_close", "positive")
ene_pre_s = n_in[(n_in.category=="ENERGY_COSTS")&(n_in.window=="pre_open")].groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).values

i_21 = int(np.where(h["year"].values >= 2021)[0][0])
i_25 = int(np.where(h["year"].values >= 2025)[0][0])
i_26 = int(np.where(h["year"].values >= 2026)[0][0])
i_26h2 = int(np.where(h["hy"].values == "2026H2")[0][0])

# 1. CRITICAL CHECK: Does `-self.event` (fading Mon M==0, Wed P==0, Fri I==0) have real edge in 2025-2026?!
print("=== 1. CHECK `-self.event` (Mon M=0 -> +1, Wed P=0 -> +1, Fri I=0 -> -1) IN 2021-24 vs 2025 vs 2026 ===")
ev_days = []
for lbl, dw, ind, dir_old in [("Mon M==0", 0, M_ind, -1), ("Wed P==0", 2, P_ind, -1), ("Fri I==0", 4, I_ind, +1)]:
    for era, ym in [("21-24", (years>=2021)&(years<=2024)), ("2025", years==2025), ("2026", years==2026), ("25-26", years>=2025)]:
        m0 = ym & (dows == dw) & (ind == 0)
        m1 = ym & (dows == dw) & (ind == 1)
        # Return of `-dir_old` on event days (BPS) and diff vs non-event days
        fade_r = -dir_old * rday[m0] * 1e4
        t0 = stats.ttest_1samp(fade_r, 0).statistic if m0.sum() > 2 else 0
        diff = (-dir_old * (rday[m0].mean() - rday[m1].mean())) * 1e4 if (m0.sum()>0 and m1.sum()>0) else 0
        if era in ("21-24", "2025", "2026", "25-26"):
            print(f"  {lbl:9s} {era:5s}: n0={m0.sum():2d} r0={rday[m0].mean()*1e4:+6.1f}bp r1={rday[m1].mean()*1e4:+5.1f}bp | fade_ev={fade_r.mean():+6.1f}bp (t={t0:+.2f}) diff={diff:+6.1f}bp")
# Pooled across all 3 event rules in 2025-2026 (and 2025 vs 2026 separately!)
for era, ym in [("2025", years==2025), ("2026", years==2026), ("25-26", years>=2025), ("26H1", np.array([x=="2026H1" for x in h.loc[d_idx,"hy"]])), ("26H2", np.array([x=="2026H2" for x in h.loc[d_idx,"hy"]]))]:
    vals = []
    for d in range(n_days):
        if not ym[d]: continue
        if dows[d]==0 and M_ind[d]==0: vals.append(+rday[d])
        elif dows[d]==2 and P_ind[d]==0: vals.append(+rday[d])
        elif dows[d]==4 and I_ind[d]==0: vals.append(-rday[d])
    a = np.array(vals) * 1e4
    t = a.mean() / (a.std(ddof=1) + 1e-9) * np.sqrt(len(a))
    hit = 100 * (a > 0).mean()
    print(f"  POOLED -event {era:5s}: n={len(a):2d}, mean={a.mean():+6.1f}bp, sd={a.std():.0f}, t={t:+.2f}, hit={hit:.0f}%")

# Also check -event mean BY YEAR in 2021..2024 (it was -330bp there) and check Tue/Thu/other non-rules!
# Wait: compare -event against exact non-event days on same weekday (Mann-Whitney / Welch t)!
vals0, vals1 = [], []
for d in range(n_days):
    if years[d] < 2025: continue
    if dows[d]==0: (vals0 if M_ind[d]==0 else vals1).append(+rday[d]*1e4)
    elif dows[d]==2: (vals0 if P_ind[d]==0 else vals1).append(+rday[d]*1e4)
    elif dows[d]==4: (vals0 if I_ind[d]==0 else vals1).append(-rday[d]*1e4)
tw = stats.ttest_ind(vals0, vals1, equal_var=False)
print(f"  POOLED 25-26 Welch t (ev==0 vs ev==1): mean0={np.mean(vals0):+.1f}bp(n={len(vals0)}) vs mean1={np.mean(vals1):+.1f}bp(n={len(vals1)}), t={tw.statistic:+.2f}, p={tw.pvalue:.4f}")

# 2. MC false-positive & detection rate for other_bot's `2 of 3 > +180bp` bomb detector!
print("\n=== 2. MC FALSE-POSITIVE RATE: other_bot (2 of 3 > 180bp) vs v2n (n>=4, mean>120, t>4.0, hit>=80%) ===")
rng = np.random.default_rng(7)
fp_o, td_o = 0, 0
for _ in range(2000):
    sr = rng.normal(0, 0.0125, size=170)
    dw = np.arange(170) % 5
    sm = (rng.random(170) < 0.80).astype(int)
    sp = (rng.random(170) < 0.80).astype(int)
    si = (rng.random(170) < 0.80).astype(int)
    hits = deque([False, False, False], maxlen=3)
    trig = 0
    for d in range(170):
        ev = (-1 if (dw[d]==0 and sm[d]==0) or (dw[d]==2 and sp[d]==0) else (+1 if (dw[d]==4 and si[d]==0) else 0))
        if sum(hits) >= 2 and ev != 0:
            trig += 1
        if ev != 0:
            hits.append(ev * sr[d] * 1e4 > 180)
    if trig > 0: fp_o += 1
    td_o += trig
print(f"  other_bot (2/3 > 180bp): FP_sessions={fp_o}/2000 ({fp_o/20:.2f}%), avg_fp_days={td_o/2000:.2f} (note: vs v2n t=4.0: 2.60%, 0.30d)")

# Check historical activations of other_bot's 2/3 > 180bp detector in 2021-2026!
hits_h = deque([False, False, False], maxlen=3)
act_2526 = []
for d in range(n_days):
    ev = (-1 if (dows[d]==0 and M_ind[d]==0) else (-1 if (dows[d]==2 and P_ind[d]==0) else (+1 if (dows[d]==4 and I_ind[d]==0) else 0)))
    if years[d] >= 2025 and sum(hits_h) >= 2:
        act_2526.append(d)
    if ev != 0:
        hits_h.append(ev * rday[d] * 1e4 > 180)
print(f"  other_bot detector active days in 2025-26: {len(act_2526)}")

# 3. EXACT SIMULATION: other_bot (exact lots & votes!), other_bot WITHOUT `-event`, other_bot scaled to 100%, and v2n!
def simulate_lots(target_lots: np.ndarray, cost_bps_side: float = 2.5, start_bar: int = 0, end_bar: int | None = None,
                  lot_size: int = 25, capital: float = 1_000_000.0):
    if end_bar is None: end_bar = N
    cash, pos, eq_prev = capital, 0, capital
    hr_rets = np.empty(end_bar - start_bar)
    completed = 0; bars_held = 0; wins = 0; entry_eq = capital
    fee = cost_bps_side / 10_000.0
    for k, t in enumerate(range(start_bar, end_bar)):
        p_open, p_close = opens[t], closes[t]
        want_pos = int(target_lots[t])
        delta = want_pos - pos
        if delta != 0:
            fill_p = p_open * (1.0 + fee if delta > 0 else 1.0 - fee)
            cash -= delta * lot_size * fill_p
            if pos != 0 and (want_pos == 0 or (pos > 0) != (want_pos > 0)):
                if bars_held >= 1:
                    completed += 1
                    if (cash + want_pos * lot_size * p_open) > entry_eq: wins += 1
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
            if cash > entry_eq: wins += 1
        eq_prev_last = eq_prev / (1.0 + hr_rets[-1])
        hr_rets[-1] = cash / eq_prev_last - 1.0
        eq_final = cash
    else:
        eq_final = eq_prev
    sd = np.std(hr_rets, ddof=1)
    sr = float(np.mean(hr_rets) / sd * np.sqrt(2040)) if sd > 0 else 0.0
    eq_c = np.cumprod(1.0 + hr_rets)
    mdd = float((eq_c / np.maximum.accumulate(eq_c) - 1.0).min() * 100.0)
    return {"sr": sr, "ret_pct": (eq_final/capital - 1)*100, "trades": completed, "hit": (wins/completed*100 if completed else 0), "mdd": mdd}

def simulate_frac(target_exp: np.ndarray, cost_bps_side: float = 2.5, start_bar: int = 0, end_bar: int | None = None,
                  lot_size: int = 25, max_lots: int = 20, capital: float = 1_000_000.0):
    if end_bar is None: end_bar = N
    cash, pos, eq_prev = capital, 0, capital
    hr_rets = np.empty(end_bar - start_bar)
    completed = 0; bars_held = 0; wins = 0; entry_eq = capital
    fee = cost_bps_side / 10_000.0
    for k, t in enumerate(range(start_bar, end_bar)):
        p_open, p_close = opens[t], closes[t]
        frac = float(np.clip(target_exp[t], -1.0, 1.0))
        if abs(frac) < 1e-12: want_pos = 0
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
                    if (cash + want_pos * lot_size * p_open) > entry_eq: wins += 1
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
            if cash > entry_eq: wins += 1
        eq_prev_last = eq_prev / (1.0 + hr_rets[-1])
        hr_rets[-1] = cash / eq_prev_last - 1.0
        eq_final = cash
    else:
        eq_final = eq_prev
    sd = np.std(hr_rets, ddof=1)
    sr = float(np.mean(hr_rets) / sd * np.sqrt(2040)) if sd > 0 else 0.0
    eq_c = np.cumprod(1.0 + hr_rets)
    mdd = float((eq_c / np.maximum.accumulate(eq_c) - 1.0).min() * 100.0)
    return {"sr": sr, "ret_pct": (eq_final/capital - 1)*100, "trades": completed, "hit": (wins/completed*100 if completed else 0), "mdd": mdd}

def build_other_bot(use_neg_event=True, use_fast=True, use_slow=True, thu_mult=2, use_late3=False):
    lots = np.zeros(N, dtype=int)
    hits = deque([False, False, False], maxlen=3)
    cs = pd.Series(closes)
    s12, s26 = cs.rolling(12).mean().values, cs.rolling(26).mean().values
    s20, s60 = cs.rolling(20).mean().values, cs.rolling(60).mean().values
    ma60d = pd.Series(d_open).rolling(60).mean().values
    for d in range(60, n_days):
        bi = d_idx[d]
        dw = dows[d]
        event = present = 0
        if dw == 0:
            if M_ind[d] == 0: event = -1
            else: present = -1
        elif dw == 2:
            if P_ind[d] == 0: event = -1
            else: present = -1
        elif dw == 4:
            if I_ind[d] == 0: event = +1
            else: present = +1
        en_v = -int(np.sign(ene_pre_s[d])) if (dw == 4 and ene_pre_s[d] != 0) else 0
        dev = (d_open[d] / ma60d[d-1] - 1.0)
        lvl_v = -int(np.sign(dev)) if abs(dev) > 0.04 else 0
        l3 = (0.25*r17[d-1] + 0.5*r18[d-1] + 1.0*r19[d-1]) / 1.75
        for j in range(12):
            t = bi + j
            if sum(hits) >= 2 and (event or present):
                v = 2 * event - present
            else:
                # Signal observed at close of t-1!
                fast = int(np.sign(s12[t-1] - s26[t-1])) if use_fast else 0
                slow = int(np.sign(s60[t-1] - s20[t-1])) if use_slow else 0
                fade = -int(np.sign(closes[t - 13 - j] - closes[t - 25 - j]))
                v = fast + slow + fade * (thu_mult if dw == 3 else 1) - (event if use_neg_event else 0)
                if dw == 4 and j >= 2:
                    v += 2 * en_v
                v += lvl_v
                if use_late3 and j == 0 and abs(l3) >= 0.0035:
                    v += -2 * int(np.sign(l3))
            lots[t] = max(-2, min(2, v))
        if event:
            hits.append(event * rday[d] * 1e4 > 180)
    return lots

def build_v2n(use_neg_ev=False):
    exp = np.zeros(N)
    ma60 = pd.Series(d_open).rolling(60, min_periods=30).mean().values
    for d in range(2, n_days):
        bi = d_idx[d]
        base = 0.35 * (-1.0 if rday[d-2] > 0 else (1.0 if rday[d-2] < 0 else 0.0))
        if d >= 60:
            base += 0.25 * np.clip(-((d_open[d] - ma60[d-1]) / ma60[d-1]) / 0.08, -1.0, 1.0)
        b_on = False
        if d >= 30:
            sc = []
            for k in range(max(0, d-60), d):
                if dows[k]==0 and M_ind[k]==0: sc.append(-rday[k])
                elif dows[k]==2 and P_ind[k]==0: sc.append(-rday[k])
                elif dows[k]==4 and I_ind[k]==0: sc.append(+rday[k])
            if len(sc) >= 4:
                a = np.array(sc)
                if a.mean() > 0.012 and a.mean()/(a.std(ddof=1)+1e-9)*np.sqrt(len(a)) > 4.0 and (a>0).mean() >= 0.80:
                    b_on = True
                    if dows[d]==0: base += (-1.0 if M_ind[d]==0 else 0.2)
                    elif dows[d]==2: base += (-1.0 if P_ind[d]==0 else 0.2)
                    elif dows[d]==4: base += (+1.0 if I_ind[d]==0 else -0.2)
        if use_neg_ev and not b_on:
            if dows[d]==0 and M_ind[d]==0: base += 0.35
            elif dows[d]==2 and P_ind[d]==0: base += 0.35
            elif dows[d]==4 and I_ind[d]==0: base -= 0.35
        s_fri = 1.0 * (-1.0 if ene_pre_s[d]>0 else (1.0 if ene_pre_s[d]<0 else 0.0)) if (dows[d]==4 and ene_pre_s[d]!=0) else 0.0
        l3 = (0.25*r17[d-1] + 0.5*r18[d-1] + 1.0*r19[d-1]) / 1.75
        s_l3 = 0.80 * (-1.0 if l3>0 else 1.0) if abs(l3) >= 0.0035 else 0.0
        for j in range(12):
            exp[bi + j] = np.clip(base + (s_fri if j >= 2 else 0.0) + (s_l3 if j == 0 else 0.0), -1.0, 1.0)
    return exp

print("\n=== 3. HEAD-TO-HEAD EXACT BACKTEST: other_bot v3 vs LIVE v2n ===")
tests = [
    ("other_bot v3 (EXACT, 2 lots)",       build_other_bot(True,  True,  True,  2, False), "lots"),
    ("other_bot NO -event (2 lots)",       build_other_bot(False, True,  True,  2, False), "lots"),
    ("other_bot NO fast (2 lots)",         build_other_bot(True,  False, True,  2, False), "lots"),
    ("other_bot NO fast,NO -ev (2 lots)",  build_other_bot(False, False, True,  2, False), "lots"),
    ("other_bot Thu=1 (2 lots)",           build_other_bot(True,  True,  True,  1, False), "lots"),
    ("other_bot +late3 (2 lots)",          build_other_bot(True,  True,  True,  2, True),  "lots"),
    ("other_bot scaled to 100% frac",      build_other_bot(True,  True,  True,  2, False) / 2.0, "frac"),
    ("other_bot NO -ev NO fast 100%",      build_other_bot(False, False, True,  1, False) / 2.0, "frac"),
    ("v2n LIVE (gemini_bot)",              build_v2n(False), "frac"),
    ("v2n + (-event .35) [test]",          build_v2n(True),  "frac"),
]
for nm, arr, mode in tests:
    sim = simulate_lots if mode == "lots" else simulate_frac
    r21 = sim(arr, 2.5, i_21, i_25)
    r25o = sim(arr, 2.5, i_25, i_26)
    r26 = sim(arr, 2.5, i_26, N)
    r26h2 = sim(arr, 2.5, i_26h2, N)
    r25 = sim(arr, 2.5, i_25, N)
    rall = sim(arr, 2.5, i_21, N)
    r25_2x = sim(arr, 5.0, i_25, N)
    ws = np.array([sim(arr, 2.5, s, s+2040)["sr"] for s in range(i_21, N-2040+1, 120)])
    print(f"  {nm:32s} | 21-24:{r21['sr']:+5.2f} | 25:{r25o['sr']:+5.2f} 26:{r26['sr']:+5.2f} 26H2:{r26h2['sr']:+5.2f} | "
          f"25-26:{r25['sr']:+5.2f}({r25['ret_pct']:+5.1f}%,{r25['trades']}tr/{r25['hit']:.0f}%) | ALL:{rall['sr']:+5.2f} | "
          f"p10={np.percentile(ws,10):+5.2f} min={ws.min():+5.2f} pos={100*(ws>0).mean():3.0f}% | 2x25:{r25_2x['sr']:+5.2f}")

# 4. Also check SEED & OPEN_SEED match against Challenge 8 CSVs?
print("\n=== 4. CHECK other_bot's SEED/OPEN_SEED vs prices_hourly.csv ===")
print("  last 5 closes in CSV:", closes[-5:].tolist())
print("  last 5 daily opens in CSV:", d_open[-6:-1].tolist())
print("  Note: last day open in CSV (2026-12-22) is", d_open[-1], "vs OPEN_SEED[-1]=1984.5 (check if 2026-12-22 or 2026-12-21)")
