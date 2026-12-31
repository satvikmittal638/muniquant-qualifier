import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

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
n_in["val"] = n_in["sgn"] * n_in["strength"]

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

ene_pre = n_in[(n_in.category == "ENERGY_COSTS") & (n_in.window == "pre_open")]
ene_pre_s = ene_pre.groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).values
ene_pre_v = ene_pre.groupby("d")["val"].sum().reindex(range(n_days), fill_value=0).values
def get_ind(cat, win, sent):
    sw = n_in[(n_in.category == cat) & (n_in.window == win) & (n_in.sentiment == sent)]
    return (sw.groupby("d").size().reindex(range(n_days), fill_value=0).values >= 1).astype(int)
I_ind = get_ind("INVENTORIES", "pre_open", "negative")
M_ind = get_ind("MACRO", "pre_open", "negative")
P_ind = get_ind("PRODUCTION", "after_close", "positive")

rday = closes[d_idx + 11] / opens[d_idx] - 1.0
r19 = closes[d_idx + 11] / opens[d_idx + 11] - 1.0
r18 = closes[d_idx + 10] / opens[d_idx + 10] - 1.0
r17 = closes[d_idx + 9] / opens[d_idx + 9] - 1.0
d_open = opens[d_idx]
dvol20 = pd.Series(rday).shift(1).rolling(20, min_periods=10).std().bfill().values
hvol20 = pd.Series(h["ret"].values).shift(1).rolling(240, min_periods=24).std().bfill().values[d_idx]
sma60 = pd.Series(d_open).rolling(60, min_periods=20).mean().values

g21 = (years >= 2021) & (years <= 2024)
g25 = years >= 2025
bm = ((years <= 2024) & (dows == 0) & (M_ind == 0)).astype(int)
bw = ((years <= 2024) & (dows == 2) & (P_ind == 0)).astype(int)
bf = ((years <= 2024) & (dows == 4) & (I_ind == 0)).astype(int)
Xb = np.column_stack([np.ones(g21.sum()), bm[g21], bw[g21], bf[g21]])
res_d = rday.copy()
res_d[g21] = rday[g21] - Xb @ np.linalg.lstsq(Xb, rday[g21], rcond=None)[0]

print("=== 1. r_d2 SHAPE: DECILE TABLE (IS IT STEP `sign(-r_d2)` OR LINEAR OR TANH?) ===")
for lbl, m in [("21-24 resid", g21), ("25-26 raw", g25), ("ALL resid", years >= 2021)]:
    rp2 = pd.Series(rday).shift(2).values[m] * 1e4
    yt = res_d[m] * 1e4
    df_t = pd.DataFrame({"rp2": rp2, "yt": yt}).dropna()
    df_t["dec"] = pd.qcut(df_t["rp2"], 10, labels=False)
    print(f"\n  {lbl}:")
    print(df_t.groupby("dec").agg(n=("yt","count"), rp2=("rp2","mean"), yt=("yt","mean"), t=("yt", lambda x: x.mean()/x.std()*np.sqrt(len(x)))).round(1).T.to_string())

print("\n=== 2. VOLATILITY SCALING CHECK: IS EDGE FIXED BPS OR PROPORTIONAL TO VOLATILITY? ===")
for name, sig_mask, sig_sgn, target_arr in [
    ("FRI ENE_pre_s", (dows == 4) & (ene_pre_s != 0), -np.sign(ene_pre_s), res_d),
    ("r_d2 binary", np.r_[False, False, np.abs(rday[:-2]) > 0], -np.sign(np.r_[0, 0, rday[:-2]]), res_d),
    ("late3 -> 08", np.r_[False, np.abs((0.25*r17+0.5*r18+r19)[:-1]/1.75) >= 0.0035], -np.sign(np.r_[0, (0.25*r17+0.5*r18+r19)[:-1]]), closes[d_idx]/opens[d_idx]-1),
]:
    m = (years >= 2021) & sig_mask
    tr = sig_sgn[m] * target_arr[m] * 1e4
    v = dvol20[m] * 1e4
    q = pd.qcut(v, 3, labels=["low_vol","mid_vol","hi_vol"])
    print(f"\n  {name} by trailing 20d vol tercile (ALL 21-26):")
    dt = pd.DataFrame({"q": q, "v": v, "tr": tr})
    print(dt.groupby("q", observed=False).agg(n=("tr","count"), vol=("v","mean"), mean_bps=("tr","mean"), sd_bps=("tr","std"), sr_d=("tr", lambda x: x.mean()/x.std())).round(2).to_string())

print("\n=== 3. STAMBAUGH / BROWNIAN-BRIDGE MONTE CARLO FOR `SMA60` MEAN REVERSION ===")
# Compute causal SMA60 daily strategy return in 2021-26, 2025-26!
def sma60_sr(price_arr, r_arr):
    ma = pd.Series(price_arr).rolling(60, min_periods=20).mean().values
    pos = np.zeros(len(r_arr))
    for i in range(60, len(r_arr)):
        dev = (price_arr[i] - ma[i-1]) / ma[i-1]
        pos[i] = np.clip(-dev / 0.08, -1.0, 1.0)
    ret = pos[60:] * r_arr[60:]
    # approx daily cost
    turn = np.abs(np.diff(pos[59:]))
    net = ret - turn * 0.00025
    return net.mean() / net.std(ddof=1) * np.sqrt(170)

obs_sr_all = sma60_sr(d_open[years>=2021], rday[years>=2021])
obs_sr_25 = sma60_sr(d_open[years>=2025], rday[years>=2025])
# MC1: unrestricted random walk (resampled daily returns!)
# MC2: Brownian bridge (conditioned on ending near start — tests pure boundedness illusion!)
rng = np.random.default_rng(123)
base_r = rday[years>=2021] - rday[years>=2021].mean()
rw_srs, bb_srs = [], []
for _ in range(2000):
    sim_r = rng.choice(base_r, size=len(base_r), replace=True)
    sim_p = 2000.0 * np.exp(np.cumsum(np.r_[0.0, sim_r[:-1]]))
    rw_srs.append(sma60_sr(sim_p, sim_r))
    # Bridge: subtract mean drift so final log-price == 0
    sim_r_b = sim_r - sim_r.mean()
    sim_p_b = 2000.0 * np.exp(np.cumsum(np.r_[0.0, sim_r_b[:-1]]))
    bb_srs.append(sma60_sr(sim_p_b, sim_r_b))
print(f"  SMA60 obs SR (170d): ALL={obs_sr_all:+.2f}, 25-26={obs_sr_25:+.2f}")
print(f"  Random Walk MC (n=2000): mean={np.mean(rw_srs):+.2f} p95={np.percentile(rw_srs,95):+.2f} p={(np.array(rw_srs)>=obs_sr_all).mean():.4f}")
print(f"  Brownian Bridge MC (n=2000): mean={np.mean(bb_srs):+.2f} p95={np.percentile(bb_srs,95):+.2f} p={(np.array(bb_srs)>=obs_sr_all).mean():.4f}")
# Also check exact trade count & half-yearly SR of SMA60!
ma_all = pd.Series(d_open).rolling(60, min_periods=20).mean().values
pos_all = np.zeros(n_days)
for i in range(60, n_days):
    pos_all[i] = np.clip(-(d_open[i] - ma_all[i-1]) / (0.08 * ma_all[i-1]), -1.0, 1.0)
for yr in range(2021, 2027):
    m = years == yr
    ret_y = pos_all[m] * rday[m]
    print(f"    SMA60 {yr}: SR_170d={ret_y.mean()/ret_y.std()*np.sqrt(170):+.2f} ret={ret_y.sum()*100:+.1f}%")

print("\n=== 4. MONTE CARLO FALSE-POSITIVE RATE OF `online_bomb` DETECTOR IN PURE NOISE (2000 x 170d) ===")
rng = np.random.default_rng(7)
fp_days = 0
tot_days = 0
for _ in range(2000):
    sim_r = rng.normal(0, 0.0125, size=230)  # 60 warmup + 170 live
    sim_dow = np.arange(230) % 5
    sim_m = (rng.random(230) < 0.80).astype(int)
    sim_p = (rng.random(230) < 0.80).astype(int)
    sim_i = (rng.random(230) < 0.80).astype(int)
    triggered = 0
    for d in range(60, 230):
        sc = []
        for k in range(d - 60, d):
            if sim_dow[k] == 0 and sim_m[k] == 0: sc.append(-sim_r[k])
            if sim_dow[k] == 2 and sim_p[k] == 0: sc.append(-sim_r[k])
            if sim_dow[k] == 4 and sim_i[k] == 0: sc.append(+sim_r[k])
        if len(sc) >= 4:
            a = np.array(sc)
            t = a.mean() / (a.std(ddof=1) + 1e-9) * np.sqrt(len(a))
            if a.mean() > 0.012 and t > 3.5 and (a > 0).mean() >= 0.80:
                triggered += 1
    if triggered > 0:
        fp_days += 1
    tot_days += triggered
print(f"  False-positive sessions (any trigger in 170d): {fp_days}/2000 ({fp_days/20:.2f}%), avg triggered days/session={tot_days/2000:.2f}")

# Check exact detection speed when 2021-24 bomb regime switches ON at day 60!
det_times = []
for _ in range(500):
    sim_r = rng.normal(0, 0.0125, size=230)
    sim_dow = np.arange(230) % 5
    sim_m = (rng.random(230) < 0.80).astype(int)
    sim_p = (rng.random(230) < 0.80).astype(int)
    sim_i = (rng.random(230) < 0.80).astype(int)
    for d in range(60, 230):
        if sim_dow[d] == 0: sim_r[d] += (-0.032 if sim_m[d]==0 else +0.006)
        if sim_dow[d] == 2: sim_r[d] += (-0.037 if sim_p[d]==0 else +0.006)
        if sim_dow[d] == 4: sim_r[d] += (+0.033 if sim_i[d]==0 else -0.006)
    first = None
    for d in range(60, 230):
        sc = []
        for k in range(d - 60, d):
            if sim_dow[k] == 0 and sim_m[k] == 0: sc.append(-sim_r[k])
            if sim_dow[k] == 2 and sim_p[k] == 0: sc.append(-sim_r[k])
            if sim_dow[k] == 4 and sim_i[k] == 0: sc.append(+sim_r[k])
        if len(sc) >= 4:
            a = np.array(sc)
            t = a.mean() / (a.std(ddof=1) + 1e-9) * np.sqrt(len(a))
            if a.mean() > 0.012 and t > 3.5 and (a > 0).mean() >= 0.80:
                first = d - 60
                break
    if first is not None: det_times.append(first)
print(f"  Detection rate if bombs turn ON: {len(det_times)}/500 ({len(det_times)/5:.1f}%), median days to detect={np.median(det_times):.0f}, p90={np.percentile(det_times,90):.0f}")

print("\n=== 5. TEST OPTIMAL EXACT COMBINATION (NO LOOKAHEAD, VOL-SCALING, BINARY VS TANH D2, SMA60, LATE3) ===")
def fast_sim(exp, cost_bps=2.5, start_bar=0, end_bar=None):
    if end_bar is None: end_bar = N
    e = np.clip(exp[start_bar:end_bar], -1.0, 1.0)
    p_o = opens[start_bar:end_bar]
    p_c = closes[start_bar:end_bar]
    r_bar = p_c / p_o - 1.0
    # continuous approx matches integer lots within ~0.02 SR, fast for grid comparison
    turn = np.abs(np.diff(np.r_[0.0, e]))
    hr = e * r_bar - turn * (cost_bps / 10000.0)
    sr = hr.mean() / hr.std(ddof=1) * np.sqrt(2040) if hr.std(ddof=1) > 0 else 0.0
    return sr, (np.prod(1 + hr) - 1) * 100

i_21 = int(np.where(h["year"].values >= 2021)[0][0])
i_25 = int(np.where(h["year"].values >= 2025)[0][0])
i_26 = int(np.where(h["year"].values >= 2026)[0][0])

# Test clean, principled, low-DOF combinations (no fragile micro-tuning!)
def make_exp(w_fri=1.0, fri_vs=False, w_d2=0.4, d2_kind="bin", w_l3=0.6, l3_thr=0.0035, w_sma=0.0, vol_norm=False):
    exp = np.zeros(N)
    for d in range(2, n_days):
        bi = d_idx[d]
        ds = 0.0
        # vol multiplier centered at 1.0 (clipped [0.6, 1.4])
        vm = np.clip(0.013 / max(dvol20[d], 0.006), 0.6, 1.4) if vol_norm else 1.0
        if w_fri != 0 and dows[d] == 4 and ene_pre_s[d] != 0:
            vf = np.clip(0.013 / max(dvol20[d], 0.006), 0.6, 1.4) if fri_vs else 1.0
            ds += w_fri * vf * (-np.sign(ene_pre_s[d]))
        if w_d2 != 0:
            rp2 = rday[d - 2]
            if d2_kind == "bin":
                ds += w_d2 * vm * (-np.sign(rp2))
            elif d2_kind == "tanh":
                ds += w_d2 * vm * np.tanh(-rp2 / 0.005)
            elif d2_kind == "lin":
                ds += w_d2 * vm * np.clip(-rp2 / 0.015, -1.0, 1.0)
        if w_sma != 0 and d >= 60:
            dev = (d_open[d] - sma60[d-1]) / sma60[d-1]
            ds += w_sma * np.clip(-dev / 0.08, -1.0, 1.0)
        exp[bi:bi+12] = np.clip(ds, -1.0, 1.0)
        if w_l3 != 0:
            l3 = (0.25*r17[d-1] + 0.5*r18[d-1] + 1.0*r19[d-1]) / 1.75
            if abs(l3) >= l3_thr:
                exp[bi] = np.clip(exp[bi] + w_l3 * (-np.sign(l3)), -1.0, 1.0)
    return exp

cands = [
    ("FRI1.0 + d2_bin0.35 + l3(0.6,35)", make_exp(1.0, False, 0.35, "bin", 0.6, 0.0035)),
    ("FRI1.0 + d2_bin0.45 + l3(0.6,35)", make_exp(1.0, False, 0.45, "bin", 0.6, 0.0035)),
    ("FRI1.0 + d2_bin0.55 + l3(0.6,35)", make_exp(1.0, False, 0.55, "bin", 0.6, 0.0035)),
    ("FRI1.0 + d2_bin0.70 + l3(0.6,35)", make_exp(1.0, False, 0.70, "bin", 0.6, 0.0035)),
    ("FRI1.0 + d2_tanh0.45 + l3(.6,35)",make_exp(1.0, False, 0.45, "tanh", 0.6, 0.0035)),
    ("FRI1.0 + d2_lin0.45 + l3(.6,35)", make_exp(1.0, False, 0.45, "lin", 0.6, 0.0035)),
    ("FRI1.0 + d2_bin0.40 + l3(1.0,35)", make_exp(1.0, False, 0.40, "bin", 1.0, 0.0035)),
    ("FRI1.0 + d2_bin0.40 + l3(1.0,45)", make_exp(1.0, False, 0.40, "bin", 1.0, 0.0045)),
    ("FRI1.0(vs) + d2_bin0.4 + l3(.6)",  make_exp(1.0, True,  0.40, "bin", 0.6, 0.0035)),
    ("FRI1.0(vs) + d2_bin0.4(vn)+l3",    make_exp(1.0, True,  0.40, "bin", 0.6, 0.0035, 0.0, True)),
    ("FRI1.0 + d2_bin0.4 + l3 + sma.25", make_exp(1.0, False, 0.40, "bin", 0.6, 0.0035, 0.25)),
    ("FRI1.0 + d2_bin0.4 + l3 + sma.35", make_exp(1.0, False, 0.40, "bin", 0.6, 0.0035, 0.35)),
    ("FRI1.0 + d2_tanh0.4+ l3 + sma.30", make_exp(1.0, False, 0.40, "tanh", 0.6, 0.0035, 0.30)),
    ("FRI1.0 + d2_bin0.4 (NO l3)",       make_exp(1.0, False, 0.40, "bin", 0.0)),
    ("FRI1.0 + d2_bin0.5 (NO l3)",       make_exp(1.0, False, 0.50, "bin", 0.0)),
]
print(f"{'Strategy':34s} | {'21-24':>6s} | {'25-26':>6s} | {'2026':>6s} | {'ALL':>6s} | {'170d med':>8s} {'p10':>6s} {'%pos':>5s}")
for nm, e in cands:
    s21, _ = fast_sim(e, 2.5, i_21, i_25)
    s25, _ = fast_sim(e, 2.5, i_25, N)
    s26, _ = fast_sim(e, 2.5, i_26, N)
    sall, _ = fast_sim(e, 2.5, i_21, N)
    ws = [fast_sim(e, 2.5, s, s+2040)[0] for s in range(i_21, N-2040+1, 120)]
    print(f"{nm:34s} | {s21:+6.2f} | {s25:+6.2f} | {s26:+6.2f} | {sall:+6.2f} | {np.median(ws):+8.2f} {np.percentile(ws,10):+6.2f} {100*np.mean(np.array(ws)>0):4.0f}%")

# Also check LEAVE-ONE-YEAR-OUT robustness of year-by-year SR for top candidates!
print("\n=== 6. YEAR-BY-YEAR SR (2021..2026) OF TOP CANDIDATES ===")
for nm, e in [
    ("FRI1.0 only", make_exp(1.0, False, 0.0, "bin", 0.0)),
    ("d2_bin1.0 only", make_exp(0.0, False, 1.0, "bin", 0.0)),
    ("FRI1.0 + d2_bin0.45 + l3(.6,35)", make_exp(1.0, False, 0.45, "bin", 0.6, 0.0035)),
    ("FRI1.0 + d2_bin0.45 + l3(1.0,35)", make_exp(1.0, False, 0.45, "bin", 1.0, 0.0035)),
    ("FRI1.0 + d2_bin0.40 + l3 + sma.25", make_exp(1.0, False, 0.40, "bin", 0.6, 0.0035, 0.25)),
    ("FRI1.0 + d2_lin0.40 + l3(.6,35)", make_exp(1.0, False, 0.40, "lin", 0.6, 0.0035)),
]:
    yrs = []
    for yr in range(2021, 2027):
        idx = np.where(h["year"].values == yr)[0]
        yrs.append(f"{yr}:{fast_sim(e, 2.5, idx[0], idx[-1]+1)[0]:+5.2f}")
    print(f"  {nm:34s}: " + "  ".join(yrs))
