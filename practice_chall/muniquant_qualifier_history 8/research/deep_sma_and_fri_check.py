import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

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

def get_ind(cat, win, sent):
    sw = n_in[(n_in.category == cat) & (n_in.window == win) & (n_in.sentiment == sent)]
    return (sw.groupby("d").size().reindex(range(n_days), fill_value=0).values >= 1).astype(int)
I_ind = get_ind("INVENTORIES", "pre_open", "negative")
M_ind = get_ind("MACRO", "pre_open", "negative")
P_ind = get_ind("PRODUCTION", "after_close", "positive")

# Residualize hourly returns inside 2021-24 bomb days (subtract daily-bucket mean? No, subtract mean bar ret per (dow, bomb, hour))
m21_d = (years >= 2021) & (years <= 2024)
rday_res = rday.copy()
for mask in [
    m21_d & (dows == 0) & (M_ind == 0), m21_d & (dows == 0) & (M_ind == 1),
    m21_d & (dows == 2) & (P_ind == 0), m21_d & (dows == 2) & (P_ind == 1),
    m21_d & (dows == 4) & (I_ind == 0), m21_d & (dows == 4) & (I_ind == 1),
]:
    rday_res[mask] = rday[mask] - rday[mask].mean()

bar_day = np.array([idx_to_day[i] for i in range(N)])
is_bomb_day = ((dows == 0) & (M_ind == 0)) | ((dows == 2) & (P_ind == 0)) | ((dows == 4) & (I_ind == 0))
is_bomb_21 = m21_d & is_bomb_day
# Hourly resid: subtract mean hourly ret for each (dow, bomb_state) in 2021-24
ret_res = rets.copy()
for dw in [0, 2, 4]:
    for bs in [False, True]:
        dm = m21_d & (dows == dw) & (is_bomb_day == bs)
        hm = dm[bar_day]
        ret_res[hm] = rets[hm] - rets[hm].mean()

# 1. FRI ENE_pre (p, n) breakdown!
print("=== 1. FRI ENE_pre (pos, neg) EXACT BREAKDOWN (08:00->20:00 and 10:00->20:00) ===")
ene_pre = n_in[(n_in.category == "ENERGY_COSTS") & (n_in.window == "pre_open")]
ep = ene_pre[ene_pre.sentiment == "positive"].groupby("d").size().reindex(range(n_days), fill_value=0).values
en = ene_pre[ene_pre.sentiment == "negative"].groupby("d").size().reindex(range(n_days), fill_value=0).values
es = ep - en
r10_20 = d_close / opens[d_idx + 2] - 1.0
r10_20_res = r10_20.copy()
for mask in [
    m21_d & (dows == 4) & (I_ind == 0), m21_d & (dows == 4) & (I_ind == 1),
]:
    r10_20_res[mask] = r10_20[mask] - r10_20[mask].mean()

print("  By net sign s = pos - neg (08->20 bps | 10->20 bps):")
for lbl, y_arr, m_yr in [
    ("21-24_res", rday_res, m21_d & (dows==4)),
    ("21-24_I=1", rday, m21_d & (dows==4) & (I_ind==1)),
    ("2025", rday, (years==2025) & (dows==4)),
    ("2026", rday, (years==2026) & (dows==4)),
    ("25-26", rday, (years>=2025) & (dows==4)),
]:
    parts = []
    for s_lbl, sm in [("s<0", es < 0), ("s=0", es == 0), ("s>0", es > 0)]:
        mm = m_yr & sm
        parts.append(f"{s_lbl}:{y_arr[mm].mean()*1e4:+5.1f}(n={mm.sum():2d})")
    print(f"    {lbl:10s} (08->20): " + " | ".join(parts))

print("  By exact (p, n) cell (08->20 bps, resid in 21-24):")
for p_v, n_v in [(0,0), (1,0), (0,1), (1,1), (2,0), (0,2), (2,1), (1,2)]:
    m1 = m21_d & (dows==4) & (ep==p_v) & (en==n_v)
    m2 = (years>=2025) & (dows==4) & (ep==p_v) & (en==n_v)
    m3 = (years==2025) & (dows==4) & (ep==p_v) & (en==n_v)
    m4 = (years==2026) & (dows==4) & (ep==p_v) & (en==n_v)
    if m1.sum()+m2.sum() == 0: continue
    def fmt(mm, y): return f"{y[mm].mean()*1e4:+5.1f}(n={mm.sum():2d})" if mm.sum()>0 else "  -  (n= 0)"
    print(f"    (p={p_v},n={n_v}): 21-24r={fmt(m1,rday_res)} | 25={fmt(m3,rday)} 26={fmt(m4,rday)} 25-26={fmt(m2,rday)}")

print("  Check FRI ENE_pre_s by half-year (10->20 bps of -sign(s)*r):")
for hy in sorted(set(hys[years>=2021])):
    m = (hys == hy) & (dows == 4) & (es != 0)
    y = r10_20_res if hy < "2025" else r10_20
    g = (-np.sign(es[m]) * y[m]).mean() * 1e4
    print(f"    {hy}: n={m.sum():2d}, g10_20={g:+5.1f}bp, hit={100*((-np.sign(es[m])*y[m])>0).mean():4.0f}%")

# 2. Continuous lag-return decay profile! (What exact lags predict r[t+1]?)
print("\n=== 2. CONTINUOUS HOURLY LAG BUCKETS -> r[t+1] (corr with cumulative past returns) ===")
cs = pd.Series(closes)
y_nxt = cs.shift(-1) / cs - 1.0
i_21 = int(np.where(h["year"].values >= 2021)[0][0])
i_25 = int(np.where(h["year"].values >= 2025)[0][0])
i_26 = int(np.where(h["year"].values >= 2026)[0][0])
m_clean21 = (h["year"].values >= 2021) & (h["year"].values <= 2024) & (~is_bomb_21[bar_day])

# Check correlation of past block return (lag a..b) with next bar r[t+1]
blocks = [(1,3), (4,6), (7,12), (13,18), (19,24), (25,30), (31,36), (37,48), (49,60), (61,72), (73,96), (97,120)]
print("  Block return (t-b -> t-a+1) corr with r[t+1] (note: bar t is lag 1):")
for a, b in blocks:
    # sum of ret[t-b+1 .. t-a+1]
    blk = cs.shift(a-1) / cs.shift(b) - 1.0
    bv = blk.values
    def cr(m):
        v = m & np.isfinite(bv) & np.isfinite(y_nxt.values)
        return np.corrcoef(bv[v], y_nxt.values[v])[0, 1]
    def cr_res(m):
        v = m & np.isfinite(bv) & np.isfinite(ret_res)
        yv = np.r_[ret_res[1:], np.nan]
        v = v & np.isfinite(yv)
        return np.corrcoef(bv[v], yv[v])[0, 1]
    c21r = cr_res((h["year"].values>=2021)&(h["year"].values<=2024))
    c25 = cr(h["year"].values==2025)
    c26 = cr(h["year"].values==2026)
    c2526 = cr(h["year"].values>=2025)
    c26h2 = cr(h["hy"].values=="2026H2")
    print(f"    lag {a:3d}-{b:3d}h: 21-24r={c21r:+.4f}  25={c25:+.4f}  26={c26:+.4f}  25-26={c2526:+.4f}  26H2={c26h2:+.4f}")

# 3. Check continuous 12h return at lag L (i.e. price[t-L]/price[t-L-12]-1) vs session-aligned d-2!
print("\n=== 3. CONTINUOUS vs SESSION-ALIGNED LAG-2 REVERSAL (predicting next 12h / rday) ===")
# Evaluate at every 08:00 bar (i.e. d_idx[d])
d_open_s = pd.Series(d_open)
for nm, sig_d in [
    ("Session -sign(rday[d-2])", -np.sign(np.r_[np.nan, np.nan, rday[:-2]])),
    ("Session -rday[d-2] lin", -np.r_[np.nan, np.nan, rday[:-2]]),
    ("Cont -(c[t-12]/c[t-24]-1)", -(np.r_[[np.nan]*n_days])),
]:
    if "Cont" in nm: continue
    for lbl, m in [("21-24r", m21_d), ("25", years==2025), ("26", years==2026), ("25-26", years>=2025), ("ALLr", years>=2021)]:
        y = rday_res if "r" in lbl else rday
        v = m & np.isfinite(sig_d)
        r = np.corrcoef(sig_d[v], y[v])[0, 1]
        if lbl == "21-24r": out = []
        out.append(f"{lbl}:{r:+.3f}")
    print(f"  {nm:28s}: " + "  ".join(out))

# Check continuous 12h-lag reversal at lag k=12,18,24,30,36 predicting next 12h (sampled at 08:00 and 14:00!)
print("  Predict day ret rday[d] (08->20) using -1*(open[d-h1] / open[d-h2] - 1) where hours back from 08:00:")
for h1, h2, desc in [(12, 24, "d-1 (12..24h ago)"), (18, 30, "18..30h ago"), (24, 36, "d-2 (24..36h ago)"), (30, 42, "30..42h ago"), (36, 48, "d-3 (36..48h ago)"), (12, 36, "12..36h ago"), (24, 48, "24..48h ago"), (12, 60, "12..60h ago"), (24, 60, "24..60h ago")]:
    s = np.full(n_days, np.nan)
    for d in range(6, n_days):
        bi = d_idx[d]
        s[d] = -(opens[bi - h1] / opens[bi - h2] - 1.0)
    out = []
    for lbl, m in [("21-24r", m21_d), ("25", years==2025), ("26", years==2026), ("25-26", years>=2025), ("ALLr", years>=2021)]:
        y = rday_res if "r" in lbl else rday
        v = m & np.isfinite(s)
        out.append(f"{lbl}:{np.corrcoef(s[v], y[v])[0,1]:+.3f}")
    print(f"    -{desc:20s}: " + "  ".join(out))

# 4. CHECK MARGINAL ALPHA OF Inv SMA(20/60), Inv SMA(24/60), SMA(12/26) CONTROLLING FOR D2_bin AND SMA60d!
print("\n=== 4. MARGINAL ALPHA REGRESSION: HOURLY ret[t+1] ON [D2_bin, SMA60d, Inv20/60, Inv24/60, Tr12/26, Tr5/24] ===")
ma60d = d_open_s.rolling(60, min_periods=30).mean().values
p_d2 = np.zeros(N); p_sma60d = np.zeros(N)
for d in range(2, n_days):
    bi = d_idx[d]
    p_d2[bi:bi+12] = -np.sign(rday[d-2])
    if d >= 60:
        p_sma60d[bi:bi+12] = np.clip(-(d_open[d] - ma60d[d-1]) / (0.08 * ma60d[d-1]), -1.0, 1.0)

def sma_p(f, s, inv=False):
    diff = cs.rolling(f).mean().values - cs.rolling(s).mean().values
    sig = -np.sign(diff) if inv else np.sign(diff)
    return np.r_[0.0, np.nan_to_num(sig[:-1].copy(), nan=0.0)]

def sma_cont(f, s, inv=False):
    # Continuous diff / close (normalized)
    diff = (cs.rolling(f).mean().values - cs.rolling(s).mean().values) / closes
    if inv: diff = -diff
    return np.r_[0.0, np.nan_to_num(diff[:-1].copy(), nan=0.0)]

feats = {
    "D2_bin": p_d2,
    "SMA60d": p_sma60d,
    "Inv20/60": sma_p(20, 60, True),
    "Inv24/60": sma_p(24, 60, True),
    "Tr12/26": sma_p(12, 26, False),
    "Tr10/24": sma_p(10, 24, False),
    "Tr5/24": sma_p(5, 24, False),
    "cInv24/60": sma_cont(24, 60, True),
    "cTr12/26": sma_cont(12, 26, False),
}

print("  Exposures corr matrix (2025-2026):")
ks = ["D2_bin", "SMA60d", "Inv20/60", "Inv24/60", "Tr12/26", "Tr10/24"]
cm = np.corrcoef([feats[k][i_25:] for k in ks])
print("            " + " ".join(f"{k:>8s}" for k in ks))
for i, k in enumerate(ks):
    print(f"  {k:9s} " + " ".join(f"{cm[i,j]:+8.2f}" for j in range(len(ks))))

print("\n  Pairwise OLS: ret[t+1] ~ D2_bin + SMA60d + X (showing t-stat of X in each era):")
for k in ["Inv20/60", "Inv24/60", "Tr12/26", "Tr10/24", "Tr5/24", "cInv24/60", "cTr12/26"]:
    line = []
    for lbl, m, y_arr in [
        ("21-24r", (h["year"].values>=2021)&(h["year"].values<=2024), ret_res),
        ("25", h["year"].values==2025, rets),
        ("26", h["year"].values==2026, rets),
        ("25-26", h["year"].values>=2025, rets),
        ("ALLr", h["year"].values>=2021, ret_res),
    ]:
        X = np.column_stack([np.ones(m.sum()), feats["D2_bin"][m], feats["SMA60d"][m], feats[k][m]])
        y = y_arr[m]
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        s2 = np.sum(resid**2) / (len(y) - X.shape[1])
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        t_x = beta[3] / se[3]
        t_d2 = beta[1] / se[1]
        line.append(f"{lbl}:tX={t_x:+.2f}(tD2={t_d2:+.2f})")
    print(f"    +{k:10s}: " + " | ".join(line))

# Also test D2_bin + Inv24/60 + Tr12/26 ALL together in OLS!
print("\n  Joint OLS: ret[t+1] ~ D2_bin + SMA60d + Inv24/60 + Tr12/26:")
for lbl, m, y_arr in [
    ("21-24r", (h["year"].values>=2021)&(h["year"].values<=2024), ret_res),
    ("25-26", h["year"].values>=2025, rets),
    ("ALLr", h["year"].values>=2021, ret_res),
]:
    cols = ["D2_bin", "SMA60d", "Inv24/60", "Tr12/26"]
    X = np.column_stack([np.ones(m.sum())] + [feats[c][m] for c in cols])
    y = y_arr[m]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    s2 = np.sum(resid**2) / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    print(f"    {lbl:6s}: " + "  ".join(f"{c}:b={beta[i+1]*1e4:+.2f}bp(t={beta[i+1]/se[i+1]:+.2f})" for i, c in enumerate(cols)))

# 5. CHECK CONTINUOUS `Inv SMA(24/60)` vs `Inv SMA(20/60)` vs `SMA(12/26)` MC p-value on FULL 6-YEAR (residualized) + 25-26!
print("\n=== 5. FULL 2021-26 RESIDUALIZED + 2025-26 MONTE CARLO TEST (1000 sims) ===")
# What is the gross SR of Tr12/26, Tr10/24, Inv20/60, Inv24/60 on 21-24 RESIDUALIZED (bombs removed)?
for k in ["D2_bin", "Inv20/60", "Inv24/60", "Tr12/26", "Tr10/24", "Tr5/24"]:
    p = feats[k]
    g21r = (p[(h["year"].values>=2021)&(h["year"].values<=2024)] * ret_res[(h["year"].values>=2021)&(h["year"].values<=2024)])
    sr21r = g21r.mean() / g21r.std(ddof=1) * np.sqrt(2040)
    g25 = p[i_25:i_26] * rets[i_25:i_26]
    sr25 = g25.mean() / g25.std(ddof=1) * np.sqrt(2040)
    g26 = p[i_26:] * rets[i_26:]
    sr26 = g26.mean() / g26.std(ddof=1) * np.sqrt(2040)
    gallr = p[i_21:] * ret_res[i_21:]
    srallr = gallr.mean() / gallr.std(ddof=1) * np.sqrt(2040)
    # Net SR approx (2.5 bps/side)
    turn = np.abs(np.diff(np.r_[0.0, p]))
    nt_allr = p[i_21:] * ret_res[i_21:] - turn[i_21:] * 0.00025
    srn_allr = nt_allr.mean() / nt_allr.std(ddof=1) * np.sqrt(2040)
    print(f"  {k:10s}: GROSS 21-24r={sr21r:+5.2f}  25={sr25:+5.2f}  26={sr26:+5.2f}  ALLr={srallr:+5.2f}  | NET ALLr={srn_allr:+5.2f}")

# 6. Check sp_rel < 0.75 on 2021-24 CLEAN non-bomb days!
sprs = h["avg_spread_usd"].values
sp_rel_causal = np.full(N, np.nan)
for hr in range(8, 20):
    idx = np.where(hours == hr)[0]
    exp_m = pd.Series(sprs[idx]).expanding(min_periods=20).mean().shift(1).values
    sp_rel_causal[idx] = sprs[idx] / exp_m
nxt = np.r_[rets[1:], np.nan]
v_c = m_clean21 & (sp_rel_causal < 0.75) & np.isfinite(nxt)
v_b = (is_bomb_21[bar_day]) & (sp_rel_causal < 0.75) & np.isfinite(nxt)
print(f"\n=== 6. sp_rel < 0.75 ON 2021-24 NON-BOMB vs BOMB DAYS ===")
print(f"  21-24 NON-BOMB: r={np.corrcoef(rets[v_c], nxt[v_c])[0,1]:+.3f} (n={v_c.sum()}), gross={(np.sign(rets[v_c])*nxt[v_c]).mean()*1e4:+.1f}bp")
print(f"  21-24 BOMB    : r={np.corrcoef(rets[v_b], nxt[v_b])[0,1]:+.3f} (n={v_b.sum()}), gross={(np.sign(rets[v_b])*nxt[v_b]).mean()*1e4:+.1f}bp")
# Also check on 21-24 NON-BOMB ALL bars
v_ca = m_clean21 & np.isfinite(nxt)
print(f"  21-24 NON-BOMB ALL bars: r={np.corrcoef(rets[v_ca], nxt[v_ca])[0,1]:+.3f} (n={v_ca.sum()})")
