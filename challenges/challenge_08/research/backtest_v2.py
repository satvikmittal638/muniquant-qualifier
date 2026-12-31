import pandas as pd
import numpy as np
from pathlib import Path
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
opens = h["open"].values
closes = h["close"].values
hours = h["hour"].values
d_idx = np.where(hours == 8)[0]
n_days = len(d_idx)
dates = h.loc[d_idx, "date"].values
dows = pd.to_datetime(dates).dayofweek.values
years = h.loc[d_idx, "year"].values
hys = h.loc[d_idx, "hy"].values
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)

ene_pre = n_in[(n_in.category == "ENERGY_COSTS") & (n_in.window == "pre_open")]
ene_pre_s = ene_pre.groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).values
def get_ind(cat, win, sent):
    sw = n_in[(n_in.category == cat) & (n_in.window == win) & (n_in.sentiment == sent)]
    return (sw.groupby("d").size().reindex(range(n_days), fill_value=0).values >= 1).astype(int)
I_ind = get_ind("INVENTORIES", "pre_open", "negative")
M_ind = get_ind("MACRO", "pre_open", "negative")
P_ind = get_ind("PRODUCTION", "after_close", "positive")

d_open = opens[d_idx]
d_close = closes[d_idx + 11]
rday = d_close / d_open - 1.0
r19 = closes[d_idx + 11] / opens[d_idx + 11] - 1.0
r18 = closes[d_idx + 10] / opens[d_idx + 10] - 1.0
r17 = closes[d_idx + 9] / opens[d_idx + 9] - 1.0

i_21 = int(np.where(h["year"].values >= 2021)[0][0])
i_25 = int(np.where(h["year"].values >= 2025)[0][0])
i_26 = int(np.where(h["year"].values >= 2026)[0][0])
i_26h2 = int(np.where(h["hy"].values == "2026H2")[0][0])

print("=== 1. SMA PLATEAU CHECK (W = 30, 40, 60, 80, 100, 120, 150, 200) ===")
for W in [30, 40, 60, 80, 100, 120, 150, 200]:
    ma = pd.Series(d_open).rolling(W, min_periods=W//2).mean().values
    pos = np.zeros(n_days)
    for d in range(W, n_days):
        dev = (d_open[d] - ma[d-1]) / ma[d-1]
        pos[d] = np.clip(-dev / 0.08, -1.0, 1.0)
    turn = np.abs(np.diff(np.r_[0.0, pos]))
    net = pos * rday - turn * 0.00025
    s21 = net[(years>=2021)&(years<=2024)].mean() / net[(years>=2021)&(years<=2024)].std(ddof=1) * np.sqrt(170)
    s25 = net[years>=2025].mean() / net[years>=2025].std(ddof=1) * np.sqrt(170)
    sall = net[years>=2021].mean() / net[years>=2021].std(ddof=1) * np.sqrt(170)
    # half-years positive
    hy_pos = sum(net[hys==hy].mean() > 0 for hy in sorted(set(hys[years>=2021])))
    print(f"  SMA{W:3d}: 21-24={s21:+.2f}  25-26={s25:+.2f}  ALL={sall:+.2f}  HY>0={hy_pos}/12  trades={int((turn>0.1).sum())}")

# Also print SMA60 by half-year (12 periods)!
ma60 = pd.Series(d_open).rolling(60, min_periods=30).mean().values
pos60 = np.zeros(n_days)
for d in range(60, n_days):
    pos60[d] = np.clip(-(d_open[d] - ma60[d-1]) / (0.08 * ma60[d-1]), -1.0, 1.0)
net60 = pos60 * rday - np.abs(np.diff(np.r_[0.0, pos60])) * 0.00025
print("  SMA60 by HY:", " ".join(f"{hy[2:]}:{net60[hys==hy].sum()*100:+.1f}%" for hy in sorted(set(hys[years>=2021]))))

# Check SMA60 scale sensitivity (0.05, 0.08, 0.12, 0.15)
print("  SMA60 scale sensitivity:")
for sc in [0.05, 0.08, 0.12, 0.15]:
    ps = np.zeros(n_days)
    for d in range(60, n_days):
        ps[d] = np.clip(-(d_open[d] - ma60[d-1]) / (sc * ma60[d-1]), -1.0, 1.0)
    nt = ps * rday - np.abs(np.diff(np.r_[0.0, ps])) * 0.00025
    print(f"    sc={sc:.2f}: 21-24={nt[(years>=2021)&(years<=2024)].mean()/nt[(years>=2021)&(years<=2024)].std()*np.sqrt(170):+.2f} "
          f"25-26={nt[years>=2025].mean()/nt[years>=2025].std()*np.sqrt(170):+.2f}")

# Check SMA60 vs SMA60_close & EMA60!
ema60 = pd.Series(d_close).ewm(span=60, adjust=False).mean().values
pos_e60 = np.zeros(n_days)
for d in range(60, n_days):
    pos_e60[d] = np.clip(-(d_open[d] - ema60[d-1]) / (0.08 * ema60[d-1]), -1.0, 1.0)
ne60 = pos_e60 * rday - np.abs(np.diff(np.r_[0.0, pos_e60])) * 0.00025
print(f"  EMA60: 21-24={ne60[(years>=2021)&(years<=2024)].mean()/ne60[(years>=2021)&(years<=2024)].std()*np.sqrt(170):+.2f}  25-26={ne60[years>=2025].mean()/ne60[years>=2025].std()*np.sqrt(170):+.2f}")

# Exact server-rules simulator
def simulate(target_exp: np.ndarray, cost_bps_side: float = 2.5, start_bar: int = 0, end_bar: int | None = None,
             lot_size: int = 25, max_lots: int = 20, capital: float = 1_000_000.0):
    if end_bar is None: end_bar = N
    cash, pos, eq_prev = capital, 0, capital
    hr_rets = []
    completed = 0
    bars_held = 0
    fee = cost_bps_side / 10_000.0
    for t in range(start_bar, end_bar):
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
                if bars_held >= 1: completed += 1
                bars_held = 0
            elif pos == 0:
                bars_held = 0
            pos = want_pos
        if pos != 0: bars_held += 1
        eq_now = cash + pos * lot_size * p_close
        hr_rets.append(eq_now / eq_prev - 1.0)
        eq_prev = eq_now
    if pos != 0:
        fill_p = closes[end_bar - 1] * (1.0 - fee if pos > 0 else 1.0 + fee)
        cash += pos * lot_size * fill_p
        if bars_held >= 1: completed += 1
        eq_prev_last = eq_prev / (1.0 + hr_rets[-1])
        hr_rets[-1] = cash / eq_prev_last - 1.0
        eq_final = cash
    else:
        eq_final = eq_prev
    hr_rets = np.array(hr_rets)
    sd = np.std(hr_rets, ddof=1)
    sr = np.mean(hr_rets) / sd * np.sqrt(2040) if sd > 0 else 0.0
    return {"sr": sr, "ret_pct": (eq_final / capital - 1.0) * 100.0, "trades": completed, "hr": hr_rets}

def build_v2(w_fri=1.0, fri_start_h=0, w_d2=0.40, d2_kind="bin", w_l3=0.60, l3_thr=0.0035,
             w_sma=0.0, sma_w=60, use_bomb=True, bomb_t=3.8, bomb_non=0.2, d2_scale=0.015):
    exp = np.zeros(N)
    ma = pd.Series(d_open).rolling(sma_w, min_periods=30).mean().values
    for d in range(2, n_days):
        bi = d_idx[d]
        base = 0.0
        # d2
        if w_d2 != 0:
            rp2 = rday[d - 2]
            if d2_kind == "bin":
                base += w_d2 * (-np.sign(rp2))
            elif d2_kind == "tanh":
                base += w_d2 * np.tanh(-rp2 / 0.005)
            elif d2_kind == "lin":
                base += w_d2 * np.clip(-rp2 / d2_scale, -1.0, 1.0)
        # SMA mean reversion (causal: uses ma[d-1] and d_open[d])
        if w_sma != 0 and d >= sma_w:
            dev = (d_open[d] - ma[d-1]) / ma[d-1]
            base += w_sma * np.clip(-dev / 0.08, -1.0, 1.0)
        # Online bomb detector (strictly causal: uses days < d)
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
        # FRI ENE_pre_s
        s_fri = 0.0
        if w_fri != 0 and dows[d] == 4 and ene_pre_s[d] != 0:
            s_fri = w_fri * (-np.sign(ene_pre_s[d]))
        # Late3 -> 08:00
        s_l3 = 0.0
        if w_l3 != 0:
            l3 = (0.25*r17[d-1] + 0.5*r18[d-1] + 1.0*r19[d-1]) / 1.75
            if abs(l3) >= l3_thr:
                s_l3 = w_l3 * (-np.sign(l3))
        for j in range(12):
            tot = base + (s_fri if j >= fri_start_h else 0.0) + (s_l3 if j == 0 else 0.0)
            exp[bi + j] = np.clip(tot, -1.0, 1.0)
    return exp

print("\n=== 2. EXACT SERVER-RULES BACKTEST: v1 (LIVE) vs v2 CANDIDATES (2.5 bps/side) ===")
strats = [
    ("v1 LIVE: lin0.4 + FRI(8) + l3 + B(3.5)", build_v2(1.0, 0, 0.40, "lin", 0.60, 0.0035, 0.0, 60, True, 3.5)),
    ("v2a: bin0.4 + FRI(8) + l3 + B(3.8)",     build_v2(1.0, 0, 0.40, "bin", 0.60, 0.0035, 0.0, 60, True, 3.8)),
    ("v2b: bin0.4 + FRI(10) + l3 + B(3.8)",    build_v2(1.0, 2, 0.40, "bin", 0.60, 0.0035, 0.0, 60, True, 3.8)),
    ("v2c: bin0.4+FRI(8)+l3+sma.25+B(3.8)",    build_v2(1.0, 0, 0.40, "bin", 0.60, 0.0035, 0.25, 60, True, 3.8)),
    ("v2d: bin0.4+FRI(10)+l3+sma.25+B(3.8)",   build_v2(1.0, 2, 0.40, "bin", 0.60, 0.0035, 0.25, 60, True, 3.8)),
    ("v2e: tanh.45+FRI(8)+l3+sma.30+B(3.8)",   build_v2(1.0, 0, 0.45, "tanh",0.60, 0.0035, 0.30, 60, True, 3.8)),
    ("v2f: bin0.4+FRI(8)+l3+sma.30 (NO B)",    build_v2(1.0, 0, 0.40, "bin", 0.60, 0.0035, 0.30, 60, False)),
    ("v2g: bin0.4+FRI(10)+l3+sma.30 (NO B)",   build_v2(1.0, 2, 0.40, "bin", 0.60, 0.0035, 0.30, 60, False)),
    ("v2h: bin0.35+FRI(10)+l3(.8)+sma.25+B",   build_v2(1.0, 2, 0.35, "bin", 0.80, 0.0035, 0.25, 60, True, 3.8)),
    ("v2i: bin0.4+FRI(10)+l3+sma.30+B(4.0)",   build_v2(1.0, 2, 0.40, "bin", 0.60, 0.0035, 0.30, 60, True, 4.0)),
    ("v2j: bin0.4+FRI(8)+l3+sma.30+B(4.0)",    build_v2(1.0, 0, 0.40, "bin", 0.60, 0.0035, 0.30, 60, True, 4.0)),
    ("v2k: bin0.35+FRI(10)+l3(.6)+sma.30+B",   build_v2(1.0, 2, 0.35, "bin", 0.60, 0.0035, 0.30, 60, True, 3.8)),
    ("v2l: bin0.4+FRI(10)+l3+sma80(.30)+B",    build_v2(1.0, 2, 0.40, "bin", 0.60, 0.0035, 0.30, 80, True, 3.8)),
]
res_map = {}
for nm, e in strats:
    r21 = simulate(e, 2.5, i_21, i_25)
    r25 = simulate(e, 2.5, i_25, N)
    r26 = simulate(e, 2.5, i_26, N)
    r26h2 = simulate(e, 2.5, i_26h2, N)
    rall = simulate(e, 2.5, i_21, N)
    ws = np.array([simulate(e, 2.5, s, s+2040)["sr"] for s in range(i_21, N-2040+1, 120)])
    # Also 2x cost (5.0 bps/side) on 25-26 and ALL!
    r25_c2 = simulate(e, 5.0, i_25, N)
    rall_c2 = simulate(e, 5.0, i_21, N)
    res_map[nm] = (e, rall, r25, ws)
    print(f"{nm:39s} | 21-24:{r21['sr']:+5.2f} | 25-26:{r25['sr']:+5.2f}({r25['ret_pct']:+5.1f}%) | 26:{r26['sr']:+5.2f} | 26H2:{r26h2['sr']:+5.2f} | ALL:{rall['sr']:+5.2f} | med={np.median(ws):+5.2f} p10={np.percentile(ws,10):+5.2f} pos={100*(ws>0).mean():3.0f}% | 2x:{r25_c2['sr']:+5.2f}/{rall_c2['sr']:+5.2f}")

# Check MC false positive rate for bomb_t = 3.8 and 4.0!
rng = np.random.default_rng(7)
print("\n=== 3. MC FALSE-POSITIVE vs DETECTION SPEED FOR `bomb_t` = 3.5, 3.8, 4.0 ===")
for bt in [3.5, 3.8, 4.0]:
    fp = 0; td = 0
    for _ in range(2000):
        sr = rng.normal(0, 0.0125, size=230)
        dw = np.arange(230) % 5
        sm = (rng.random(230) < 0.80).astype(int)
        sp = (rng.random(230) < 0.80).astype(int)
        si = (rng.random(230) < 0.80).astype(int)
        trig = 0
        for d in range(60, 230):
            sc = [-sr[k] for k in range(d-60,d) if (dw[k]==0 and sm[k]==0) or (dw[k]==2 and sp[k]==0)] + [sr[k] for k in range(d-60,d) if dw[k]==4 and si[k]==0]
            if len(sc) >= 4:
                a = np.array(sc)
                if a.mean() > 0.012 and a.mean()/(a.std(ddof=1)+1e-9)*np.sqrt(len(a)) > bt and (a>0).mean() >= 0.80:
                    trig += 1
        if trig > 0: fp += 1
        td += trig
    det = []
    for _ in range(300):
        sr = rng.normal(0, 0.0125, size=230)
        dw = np.arange(230) % 5
        sm = (rng.random(230) < 0.80).astype(int)
        sp = (rng.random(230) < 0.80).astype(int)
        si = (rng.random(230) < 0.80).astype(int)
        for d in range(60, 230):
            if dw[d]==0: sr[d] += (-0.032 if sm[d]==0 else +0.006)
            if dw[d]==2: sr[d] += (-0.037 if sp[d]==0 else +0.006)
            if dw[d]==4: sr[d] += (+0.033 if si[d]==0 else -0.006)
        for d in range(60, 230):
            sc = [-sr[k] for k in range(d-60,d) if (dw[k]==0 and sm[k]==0) or (dw[k]==2 and sp[k]==0)] + [sr[k] for k in range(d-60,d) if dw[k]==4 and si[k]==0]
            if len(sc) >= 4:
                a = np.array(sc)
                if a.mean() > 0.012 and a.mean()/(a.std(ddof=1)+1e-9)*np.sqrt(len(a)) > bt and (a>0).mean() >= 0.80:
                    det.append(d - 60); break
    print(f"  bomb_t={bt:.1f}: FP_sessions={fp}/2000 ({fp/20:.2f}%), avg_fp_days={td/2000:.2f} | detect={len(det)}/300 ({len(det)/3:.1f}%), med={np.median(det):.0f}d, p90={np.percentile(det,90):.0f}d")

# Plot equity curves & rolling 170d Sharpe of v1 vs v2i vs v2f!
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
for label, key in [
    ("v1 (lin d2 + FRI8 + l3 + B3.5)", "v1 LIVE: lin0.4 + FRI(8) + l3 + B(3.5)"),
    ("v2f (bin d2 + FRI8 + l3 + SMA60, NO B)", "v2f: bin0.4+FRI(8)+l3+sma.30 (NO B)"),
    ("v2j (bin d2 + FRI8 + l3 + SMA60 + B4.0)", "v2j: bin0.4+FRI(8)+l3+sma.30+B(4.0)"),
    ("v2i (bin d2 + FRI10 + l3 + SMA60 + B4.0)", "v2i: bin0.4+FRI(10)+l3+sma.30+B(4.0)"),
]:
    _, rall, _, ws = res_map[key]
    eq = np.cumprod(1.0 + rall["hr"])
    axes[0].plot(h["timestamp"].values[i_21:], eq, lw=1.1, label=f"{label} (SR={rall['sr']:.2f})")
    axes[1].plot(ws, lw=1.2, label=f"{label} (med={np.median(ws):.2f})")
axes[0].set_yscale("log"); axes[0].axvline(pd.Timestamp("2025-01-01"), color="r", ls="--", lw=0.8)
axes[0].set_title("Cumulative Equity (Log, Exact Costs & Lots)")
axes[0].legend(fontsize=7)
axes[1].axhline(0, color="k", lw=0.7)
axes[1].set_title("Rolling 170-Day Session Sharpe (step=10d)")
axes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig(OUT / "v2_comparison.png", dpi=140)
print(f"Saved {OUT / 'v2_comparison.png'}")
