import pandas as pd
import numpy as np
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
h["qtr"] = h["year"].astype(str) + "Q" + ((h["timestamp"].dt.month - 1) // 3 + 1).astype(str)
h["bar_idx"] = np.arange(len(h))
ts_to_idx = dict(zip(h["timestamp"], h["bar_idx"]))
n["t_idx"] = n["tradable_from_bar"].map(ts_to_idx)
n_in = n.dropna(subset=["t_idx"]).copy()
n_in["t_idx"] = n_in["t_idx"].astype(int)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)

d_idx = h.index[h["hour"] == 8].values
dates = h.loc[d_idx, "date"].values
n_days = len(d_idx)
idx_to_day = {bi + j: di for di, bi in enumerate(d_idx) for j in range(12)}
n_in["d"] = n_in["t_idx"].map(idx_to_day)

cols = {
    "date": dates, "year": h.loc[d_idx, "year"].values,
    "hy": h.loc[d_idx, "hy"].values, "qtr": h.loc[d_idx, "qtr"].values,
    "dow": pd.to_datetime(dates).dayofweek,
    "open": h["open"].values[d_idx], "close": h["close"].values[d_idx + 11],
    "rday": h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0,
}
for j in range(12):
    cols[f"r{j}"] = h["ret"].values[d_idx + j]
for c, w, s, nm in [("INVENTORIES","pre_open","negative","I"), ("MACRO","pre_open","negative","M"), ("PRODUCTION","after_close","positive","P")]:
    sw = n_in[(n_in.category==c)&(n_in.window==w)&(n_in.sentiment==s)]
    cols[nm] = (sw.groupby("d").size().reindex(range(n_days), fill_value=0).values >= 1).astype(int)
ene_pre = n_in[(n_in.category=="ENERGY_COSTS")&(n_in.window=="pre_open")]
cols["ENE_pre_s"] = ene_pre.groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).astype(int).values
df = pd.DataFrame(cols)
df["bomb_m"] = ((df.year<=2024)&(df.dow==0)&(df.M==0)).astype(int)
df["bomb_w"] = ((df.year<=2024)&(df.dow==2)&(df.P==0)).astype(int)
df["bomb_f"] = ((df.year<=2024)&(df.dow==4)&(df.I==0)).astype(int)
g21_m = df.year.between(2021, 2024)
Xb = np.column_stack([np.ones(g21_m.sum()), df.loc[g21_m, ["bomb_m","bomb_w","bomb_f"]].values])
df["res_d"] = df["rday"].values
df.loc[g21_m, "res_d"] = df.loc[g21_m, "rday"].values - Xb @ np.linalg.lstsq(Xb, df.loc[g21_m, "rday"].values, rcond=None)[0]

print("=== 1. CHECK 4-DAY CYCLE (L1..L36) IN 2021-24 res_d, 2025, 2026, AND 2025-26! ===")
for lbl, m in [("21-24_res", g21_m), ("25-26", df.year>=2025), ("2025", df.year==2025), ("2026", df.year==2026), ("2026H2", df.hy=="2026H2")]:
    y = df.loc[m, "res_d"].values
    acs = [np.corrcoef(y[:-l], y[l:])[0,1] for l in range(1, 33)]
    print(f"  {lbl:10s} L1..16 : " + " ".join(f"{l:2d}:{acs[l-1]:+.2f}" for l in range(1, 17)))
    print(f"  {lbl:10s} L17..32: " + " ".join(f"{l:2d}:{acs[l-1]:+.2f}" for l in range(17, 33)))
    # Test exact T=4.0 alternating correlation on even lags 2..20
    ev = np.array([acs[l-1] * (-1 if (l//2)%2==1 else 1) for l in range(2, 22, 2)])
    t_ev = ev.mean() * np.sqrt(len(y) * len(ev))
    print(f"    T=4d alt-even score (L2..L20): mean={ev.mean():+.4f} t={t_ev:+.2f}")

# Check exact FFT period peak in 2025-26 (and check T=3.9..4.0!)
y25 = df[df.year>=2025]["rday"].values
f = np.fft.rfftfreq(len(y25), d=1.0)
p25 = np.abs(np.fft.rfft(y25 - y25.mean()))**2
print("\n  2025-26 FFT around period 3.5..4.5d (freq 0.222..0.286):")
m_band = (f >= 0.22) & (f <= 0.29)
mp = p25[1:].mean()
for fi, pi in zip(f[m_band], p25[m_band]):
    if pi / mp > 2.0:
        print(f"    freq={fi:.4f} (T={1/fi:.3f}d): {pi/mp:.2f}x mean")

print("\n=== 2. CHECK *12->13*, *14->next 14*, *16->17*, *17->19*, *19->08* ACROSS 12 HALF-YEARS ===")
df["r19_p"] = df["r11"].shift(1)
df["r18_p"] = df["r10"].shift(1)
df["r17_p"] = df["r9"].shift(1)
df["r14_p"] = df["r6"].shift(1)
# Build residualized hourly returns in 2021-24 too
R_all = df[[f"r{j}" for j in range(12)]].values.copy()
R_res = R_all.copy()
R_res[g21_m] = R_all[g21_m] - Xb @ np.linalg.lstsq(Xb, R_all[g21_m], rcond=None)[0]
for j in range(12):
    df[f"rr{j}"] = R_res[:, j]
df["rr19_p"] = df["rr11"].shift(1)
df["rr14_p"] = df["rr6"].shift(1)

print(f"{'HY':6s} {'12>13':6s} {'14>14':6s} {'16>17':6s} {'17>19':6s} {'19>08':6s} {'late3>8':7s} {'r_d2>rd':7s} {'fri_ene':7s}")
for hy, g in df[df.year>=2021].groupby("hy"):
    if len(g) < 50: continue
    def cr(a, b):
        mm = g[[a, b]].notna().all(axis=1)
        return np.corrcoef(g.loc[mm, a], g.loc[mm, b])[0, 1]
    late3 = 0.25*df.rr9.shift(1) + 0.5*df.rr10.shift(1) + 1.0*df.rr11.shift(1)
    g = g.copy(); g["late3"] = late3.loc[g.index]
    g["rd2"] = df.res_d.shift(2).loc[g.index]
    gf = g[g.dow==4]
    c_fe = np.corrcoef(-gf.ENE_pre_s, gf.res_d)[0,1] if len(gf)>5 else 0
    print(f"{hy:6s} {cr('rr4','rr5'):+6.2f} {cr('rr6','rr6_tmp' if False else 'rr14_p'):+6.2f} {cr('rr8','rr9'):+6.2f} {cr('rr9','rr11'):+6.2f} {cr('rr19_p','rr0'):+6.2f} {cr('late3','rr0'):+7.2f} {cr('rd2','res_d'):+7.2f} {c_fe:+7.2f}")

# Print exact summary stats (gross & net bps, t, hits) for 12->13, 14->14, 19->08, late3->08, r_d2->day, fri_ene!
print("\n=== 3. SUMMARY OF EVERY CANDIDATE (21-24 res vs 25-26 vs ALL) ===")
# Helper: directional trade return in bps (gross & net of 5bps RT)
late3_all = 0.25*df.r9.shift(1) + 0.5*df.r10.shift(1) + 1.0*df.r11.shift(1)
rd2_all = df.rday.shift(2)
cands = [
    ("12->13 cont", df.r4, df.r5, +1, "bar"),
    ("14->14 rev ", df.r6.shift(1), df.r6, -1, "bar"),
    ("16->17 cont", df.r8, df.r9, +1, "bar"),
    ("17->19 cont", df.r9, df.r11, +1, "bar"),
    ("19->08 rev ", df.r11.shift(1), df.r0, -1, "bar"),
    ("late3->08 r", late3_all, df.r0, -1, "bar"),
    ("19*vol->08 ", df.r11.shift(1)*pd.Series(h["volume_lots"].values[d_idx+11]).shift(1), df.r0, -1, "bar"),
    ("r_d2->day  ", rd2_all, df.rday, -1, "day"),
    ("r_d2->res  ", rd2_all, df.res_d, -1, "day"),
    ("r_d2->r0919", rd2_all, pd.Series(h["close"].values[d_idx+11]/h["open"].values[d_idx+1]-1), -1, "day"),
    ("fri_ene->d ", pd.Series(np.where(df.dow==4, df.ENE_pre_s, 0.0)), df.rday, -1, "day"),
    ("fri_ene->rs", pd.Series(np.where(df.dow==4, df.ENE_pre_s, 0.0)), df.res_d, -1, "day"),
]
for nm, sig, tgt, d_sgn, kind in cands:
    row = []
    for lbl, m in [("21-24", g21_m), ("25-26", df.year>=2025), ("ALL", df.year>=2021)]:
        ok = m & sig.notna() & tgt.notna() & (sig != 0)
        s = np.sign(sig[ok].values) * d_sgn
        r = s * tgt[ok].values * 1e4
        t = r.mean() / r.std(ddof=1) * np.sqrt(len(r))
        row.append(f"{lbl}:n={len(r):4d} g={r.mean():+5.1f} n5={r.mean()-5:+5.1f} t={t:+5.2f} h={(r>0).mean():.2f}")
    print(f"  {nm}: " + " | ".join(row))

# Check exact 14->14 (is it really 14:00->14:00, and what about 14:00 magnitude?)
print("\n=== 4. CHECK 14->14 & 12->13 & 19->08 BY SIGNAL MAGNITUDE (2025-26 & ALL) ===")
for nm, sig, tgt, d_sgn in [("12->13 cont", df.r4, df.r5, +1), ("14->14 rev", df.r6.shift(1), df.r6, -1), ("19->08 rev", df.r11.shift(1), df.r0, -1), ("late3->08 rev", late3_all, df.r0, -1)]:
    ok = (df.year>=2021) & sig.notna() & tgt.notna()
    s = sig[ok].values; y = tgt[ok].values * 1e4
    for thr_bps in [0, 15, 25, 35, 50]:
        mt = np.abs(s) * 1e4 >= thr_bps
        tr = np.sign(s[mt]) * d_sgn * y[mt]
        if len(tr) > 10:
            # also check 25-26 subset
            yr25 = df.year[ok].values[mt] >= 2025
            tr25 = tr[yr25]
            print(f"  {nm:14s} |sig|>={thr_bps:2d}bp: ALL n={len(tr):4d} g={tr.mean():+5.1f} net={tr.mean()-5:+5.1f} t={tr.mean()/tr.std()*np.sqrt(len(tr)):+4.2f} | 25-26 n={len(tr25):3d} g={tr25.mean():+5.1f} net={tr25.mean()-5:+5.1f}")

# Check exact 4-day cycle trading test on 2025 vs 2026!
print("\n=== 5. TEST *SIMPLE* `2025-26` L1/L2/L4/L6/L8/L12 CYCLE SIGNAL ===")
# Strictly out-of-sample? Check lag-8 and lag-4 and lag-2!
for nm, sig in [
    (" -r[d-2]", -df.rday.shift(2)),
    (" +r[d-4]", +df.rday.shift(4)),
    (" -r[d-6]", -df.rday.shift(6)),
    (" +r[d-8]", +df.rday.shift(8)),
    (" +r[d-12]", +df.rday.shift(12)),
    (" 4d_comb", -df.rday.shift(2) + df.rday.shift(4) - df.rday.shift(6) + df.rday.shift(8)),
    (" 4d_2_4_6_8_12", -df.rday.shift(2) + df.rday.shift(4) - df.rday.shift(6) + df.rday.shift(8) + df.rday.shift(12)),
]:
    parts = []
    for lbl, m in [("21-24_res", g21_m), ("2025", df.year==2025), ("2026", df.year==2026), ("25-26", df.year>=2025)]:
        ok = m & sig.notna()
        tr = np.sign(sig[ok].values) * df.res_d[ok].values * 1e4
        parts.append(f"{lbl}:g={tr.mean():+5.1f}(t={tr.mean()/tr.std()*np.sqrt(len(tr)):+.2f})")
    print(f"  {nm:15s}: " + " | ".join(parts))

# PLOT DIAGNOSTIC GRAPHS!
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
# 1. Price path
axes[0,0].plot(pd.to_datetime(dates), df["open"].values, lw=0.8)
axes[0,0].axvline(pd.Timestamp("2025-01-01"), color="r", ls="--", lw=1, label="2025-01-01 break")
axes[0,0].set_title("Daily Open Price (2020-12 to 2026-12)")
axes[0,0].legend(fontsize=8)
# 2. Mon/Wed/Fri bombs before vs after 2025
cats_b = ["MON M=0","MON M=1","WED P=0","WED P=1","FRI I=0","FRI I=1"]
m21 = [
    df[g21_m&(df.dow==0)&(df.M==0)].rday.mean()*1e4,
    df[g21_m&(df.dow==0)&(df.M==1)].rday.mean()*1e4,
    df[g21_m&(df.dow==2)&(df.P==0)].rday.mean()*1e4,
    df[g21_m&(df.dow==2)&(df.P==1)].rday.mean()*1e4,
    df[g21_m&(df.dow==4)&(df.I==0)].rday.mean()*1e4,
    df[g21_m&(df.dow==4)&(df.I==1)].rday.mean()*1e4,
]
m25 = [
    df[(df.year>=2025)&(df.dow==0)&(df.M==0)].rday.mean()*1e4,
    df[(df.year>=2025)&(df.dow==0)&(df.M==1)].rday.mean()*1e4,
    df[(df.year>=2025)&(df.dow==2)&(df.P==0)].rday.mean()*1e4,
    df[(df.year>=2025)&(df.dow==2)&(df.P==1)].rday.mean()*1e4,
    df[(df.year>=2025)&(df.dow==4)&(df.I==0)].rday.mean()*1e4,
    df[(df.year>=2025)&(df.dow==4)&(df.I==1)].rday.mean()*1e4,
]
x = np.arange(len(cats_b))
axes[0,1].bar(x - 0.18, m21, width=0.35, label="2021-24")
axes[0,1].bar(x + 0.18, m25, width=0.35, label="2025-26")
axes[0,1].set_xticks(x); axes[0,1].set_xticklabels(cats_b, rotation=25, fontsize=8)
axes[0,1].axhline(0, color="k", lw=0.7); axes[0,1].set_title("Mon/Wed/Fri News Signals (bps)")
axes[0,1].legend(fontsize=8)
# 3. Daily ACF lags 1..20 (2021-24 res vs 2025-26)
lags = np.arange(1, 21)
ac21 = [np.corrcoef(df.loc[g21_m,"res_d"].values[:-l], df.loc[g21_m,"res_d"].values[l:])[0,1] for l in lags]
ac25 = [np.corrcoef(df.loc[df.year>=2025,"rday"].values[:-l], df.loc[df.year>=2025,"rday"].values[l:])[0,1] for l in lags]
axes[0,2].bar(lags - 0.18, ac21, width=0.35, label="2021-24 resid")
axes[0,2].bar(lags + 0.18, ac25, width=0.35, label="2025-26 raw")
axes[0,2].axhline(0, color="k", lw=0.7)
axes[0,2].axhline(1.96/np.sqrt(515), color="orange", ls="--", lw=0.7)
axes[0,2].axhline(-1.96/np.sqrt(515), color="orange", ls="--", lw=0.7)
axes[0,2].set_title("Daily Return ACF (lags 1..20)")
axes[0,2].legend(fontsize=8)
# 4. FRI ENE_pre_s half-yearly gross bps
hys = sorted([hy for hy in df[df.year>=2021].hy.unique()])
fe_vals = []
for hy in hys:
    gf = df[(df.hy==hy)&(df.dow==4)&(df.ENE_pre_s!=0)]
    fe_vals.append((-np.sign(gf.ENE_pre_s) * gf.res_d * 1e4).mean())
axes[1,0].bar(range(len(hys)), fe_vals, color=["tab:green" if v>0 else "tab:red" for v in fe_vals])
axes[1,0].set_xticks(range(len(hys))); axes[1,0].set_xticklabels([s[2:] for s in hys], rotation=45, fontsize=7)
axes[1,0].axhline(0, color="k", lw=0.7); axes[1,0].set_title("FRI -sign(ENE_pre_s) Gross bps (12/12 > 0)")
# 5. Rolling r_d2 -> rday by half-year
d2_vals = []
for hy in hys:
    g = df[(df.hy==hy)].copy()
    g["rd2"] = df.res_d.shift(2).loc[g.index]
    g = g.dropna()
    d2_vals.append((-np.sign(g.rd2) * g.res_d * 1e4).mean())
axes[1,1].bar(range(len(hys)), d2_vals, color=["tab:green" if v>0 else "tab:red" for v in d2_vals])
axes[1,1].set_xticks(range(len(hys))); axes[1,1].set_xticklabels([s[2:] for s in hys], rotation=45, fontsize=7)
axes[1,1].axhline(0, color="k", lw=0.7); axes[1,1].set_title("Daily Lag-2 Reversal Gross bps (resid)")
# 6. 19:00 -> 08:00 reversal by half-year
o_vals = []
for hy in hys:
    g = df[(df.hy==hy)].copy()
    g["r19p"] = df.rr11.shift(1).loc[g.index]
    g = g.dropna()
    o_vals.append((-np.sign(g.r19p) * g.rr0 * 1e4).mean())
axes[1,2].bar(range(len(hys)), o_vals, color=["tab:green" if v>0 else "tab:red" for v in o_vals])
axes[1,2].set_xticks(range(len(hys))); axes[1,2].set_xticklabels([s[2:] for s in hys], rotation=45, fontsize=7)
axes[1,2].axhline(0, color="k", lw=0.7); axes[1,2].set_title("19:00 -> 08:00 Reversal Gross bps (resid)")

plt.tight_layout()
plt.savefig(OUT / "eda16_diagnostics.png", dpi=140)
print(f"\nSaved diagnostic chart to {OUT / 'eda16_diagnostics.png'}")
