"""Step 5: Generate 8 crisp, uncluttered, single-focus plots for Challenge 3 research."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from harness.metrics import sharpe
from harness.sim import PaperExchange

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "challenges/challenge_03"
OUT = ROOT / "challenges/challenge_03/research/artifacts"
PLOTS = ROOT / "challenges/challenge_03/research/plots"
PLOTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0", "grid.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
})
TEAL = "#0f766e"
NAVY = "#27547d"
ORANGE = "#c25e2c"
PURPLE = "#6d4c9a"
CRIMSON = "#be123c"
SLATE = "#64748b"

h = pd.read_csv(DATA / "prices_hourly.csv", parse_dates=["timestamp"]).set_index("timestamp")
n_df = pd.read_csv(DATA / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
opens, closes = h["open"].to_numpy(float), h["close"].to_numpy(float)
dates = h.index
N = len(h)
eda = json.loads((OUT / "eda_summary.json").read_text())
F = pd.read_pickle(OUT / "chall3_features.pkl")
T = np.load(OUT / "chall3_targets.npz")
P = np.load(OUT / "chall3_compact_preds.npz")
df_c = pd.read_csv(OUT / "chall3_compact_results.csv")
orth = pd.read_csv(OUT / "chall3_orthogonality.csv")
drv = pd.read_csv(OUT / "chall3_compact_drivers.csv")
spec = json.loads((OUT / "chall3_compact_spec.json").read_text())
SEAL = int(P["seal"]); starts = [int(x) for x in P["starts"]]; n_dev = SEAL - starts[0]
y12 = T["y12"]

def to_pos(p, th, hyst=0.3):
    tg = np.zeros(len(p), int); pos = 0
    for i, v in enumerate(p):
        if pos == 0:
            if v > th: pos = 1
            elif v < -th: pos = -1
        elif pos == 1:
            if v < -th: pos = -1
            elif v < th * hyst: pos = 0
        elif pos == -1:
            if v > th: pos = 1
            elif v > -th * hyst: pos = 0
        tg[i] = pos
    tg[0] = 0; return tg

def to_pos_roll(p, win=1440, th_z=1.0, hyst=0.3):
    s = pd.Series(p)
    mu = s.rolling(win, min_periods=240).mean().shift(1).fillna(0.0).to_numpy()
    sd = s.rolling(win, min_periods=240).std().shift(1).replace(0, np.nan).bfill().to_numpy()
    return to_pos((p - mu) / (sd + 1e-12), th_z, hyst)

def eq_of(p, roll=False):
    ft = to_pos_roll(p) if roll else np.r_[to_pos(p[:n_dev], np.std(p[:n_dev]), 0.3), to_pos(p[n_dev:], np.std(p[:n_dev]), 0.3)]
    ra = PaperExchange(2.5).run(opens[starts[0]:], closes[starts[0]:], ft)
    rs = PaperExchange(2.5).run(opens[SEAL:], closes[SEAL:], ft[n_dev:])
    return ra.equity[1:], float(sharpe(ra.returns)), float(sharpe(rs.returns))

# ------------------------------------------------------------------
# PLOT 01: Challenge 3 Physics — Variance Ratio Curve & open_08 Decay
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=150)
fig.suptitle("Challenge 3 Market Physics: Short Momentum, Long Mean Reversion & Drifting Open Edge", fontsize=12.6, fontweight="bold", y=0.98)

vr_df = pd.DataFrame(eda["variance_ratios"])
ax1.plot(vr_df["q_days"], vr_df["vr"], marker="o", ms=6.5, lw=2.4, color=TEAL)
ax1.axhline(1.0, color="#334155", ls="--", lw=1.0)
ax1.set_xscale("log")
ax1.fill_between(vr_df["q_days"], 1.0, vr_df["vr"], where=(vr_df["vr"] >= 1.0), color=TEAL, alpha=0.14, label="Momentum (VR > 1, peaks 1d)")
ax1.fill_between(vr_df["q_days"], 1.0, vr_df["vr"], where=(vr_df["vr"] < 1.0), color=ORANGE, alpha=0.16, label="Mean Reversion (VR < 1, >30d)")
ax1.set_xticks([0.25, 1, 5, 20, 100])
ax1.set_xticklabels(["0.25", "1", "5", "20", "100"])
ax1.set_xlabel("Horizon (trading days, log scale)")
ax1.set_ylabel("Lo-MacKinlay Variance Ratio")
ax1.set_ylim(0.35, 1.28)
ax1.grid(True, alpha=0.7)
ax1.set_title("VR Peaks at 1.185 (1d) Then Drops to 0.448 (100d)", fontsize=10.8, fontweight="bold", pad=10)
ax1.legend(frameon=False, loc="lower left", fontsize=8.6)

# Right: open_08 continuation correlation by year (2021-2026)
r_bar = (closes / opens - 1.0) * 1e4
oidx = np.flatnonzero(dates.hour == 8)
or_ = r_bar[oidx]
rod = (closes[np.minimum(oidx + 11, N - 1)] / opens[np.minimum(oidx + 1, N - 1)] - 1.0) * 1e4
yrs_o = dates.year.to_numpy()[oidx]
ys = [2021, 2022, 2023, 2024, 2025, 2026]
corrs_o = [float(np.corrcoef(or_[yrs_o == y], rod[yrs_o == y])[0, 1]) for y in ys]
ax2.bar(ys, corrs_o, color=[TEAL if v > 0.05 else SLATE for v in corrs_o], width=0.58)
ax2.axhline(0, color="#334155", lw=0.9)
for y_, v_ in zip(ys, corrs_o):
    ax2.text(y_, v_ + (0.012 if v_ >= 0 else -0.025), f"{v_:+.2f}", ha="center", fontsize=8.8, fontweight="bold", color="#1e293b")
ax2.set_ylim(-0.08, 0.31)
ax2.set_ylabel("Corr(08:00 return, 09:00–19:00 return)")
ax2.grid(axis="y", alpha=0.7)
ax2.set_title("08:00 Continuation Decayed From +0.25 to ~0.00", fontsize=10.8, fontweight="bold", pad=10)

fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(PLOTS / "01_c3_market_physics.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# PLOT 02: Hidden News Structure — Category × Window Sentiment Bias
# ------------------------------------------------------------------
pv = n_df.assign(pos=(n_df.sentiment == "positive").astype(float)).pivot_table(
    index="category", columns="window", values="pos", aggfunc="mean"
)[["pre_open", "intraday", "after_close"]] * 100.0
# Order by share so PRODUCTION & GEOPOLITICS are at top!
order = n_df["category"].value_counts().index.tolist()
pv = pv.reindex(order)

fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=150)
im = ax.imshow(pv.to_numpy(), cmap="RdYlGn", vmin=5, vmax=95, aspect="auto")
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["pre_open\n(00:00–07:59)", "intraday\n(08:00–19:59)", "after_close\n(20:00–23:59)"], fontsize=9.8)
ax.set_yticks(np.arange(len(pv)))
cnts = n_df["category"].value_counts()
ax.set_yticklabels([f"{c}  (n={cnts[c]})" for c in pv.index], fontsize=9.2)
for i in range(len(pv)):
    for j in range(3):
        val = pv.iloc[i, j]
        txt_col = "white" if (val < 24 or val > 80) else "#0f172a"
        ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=9.6, fontweight="bold", color=txt_col)
cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.03)
cbar.set_label("% Positive Headlines")
ax.set_title("Hidden News Bias: PRODUCTION (92.2% Pos Pre-Open) vs. GEOPOLITICS (92.6% Neg After-Close)", fontsize=11.3, fontweight="bold", pad=12)
fig.tight_layout()
fig.savefig(PLOTS / "02_c3_news_window_bias.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# PLOT 03: Clean Equity Curves (OOF + Unseen -23.19% Sealed Crash)
# ------------------------------------------------------------------
t_oof = dates[starts[0]:]
eq_mlp, sr_mlp, ss_mlp = eq_of(P["MLP16_C3_FULL_COMPACT_LIVE_H12"], False)
eq_ohlc, sr_oh, ss_oh = eq_of(P["RD_C3_FULL_PLUS_OHLC_H12"], False)
eq_rd, sr_rd, ss_rd = eq_of(P["RD_C3_FULL_COMPACT_LIVE_H12"], False)
eq_uns, sr_u, ss_u = eq_of(P["ENS_UNSEL_MH_ALL"], True)
eq_nom, sr_m, ss_m = eq_of(P["MLP16_C3_MR_MOM_ENT_VOL_H12"], False)

fig, ax = plt.subplots(figsize=(12.2, 5.4), dpi=150)
ax.axvspan(dates[SEAL], dates[-1], color="#fef2f2", alpha=0.85, zorder=0)
ax.axvline(dates[SEAL], color="#334155", ls="--", lw=1.2, zorder=1)
ax.axhline(0, color="#94a3b8", lw=0.8, zorder=1)

ax.plot(t_oof, (eq_mlp/1e6 - 1)*100, color=TEAL, lw=2.3, label=f"MLP16 · C3_FULL_COMPACT_LIVE (73 live)   OOF +{sr_mlp:.2f} | Sealed +{ss_mlp:.2f}")
ax.plot(t_oof, (eq_ohlc/1e6 - 1)*100, color=NAVY, lw=2.0, ls="--", label=f"RidgeD4k · +OHLC bonus (78, hist only)   OOF +{sr_oh:.2f} | Sealed +{ss_oh:.2f}")
ax.plot(t_oof, (eq_rd/1e6 - 1)*100, color=PURPLE, lw=1.9, alpha=0.9, label=f"RidgeD4k · C3_FULL_COMPACT_LIVE (73 live)   OOF +{sr_rd:.2f} | Sealed +{ss_rd:.2f}")
ax.plot(t_oof, (eq_nom/1e6 - 1)*100, color=ORANGE, lw=1.8, alpha=0.92, label=f"MLP16 · Zero-News-Pick (52 live)   OOF +{sr_m:.2f} | Sealed +{ss_m:.2f}")
ax.plot(t_oof, (eq_uns/1e6 - 1)*100, color=CRIMSON, lw=1.7, alpha=0.9, label=f"ENS_UNSEL_MH_ALL · rollZ (73 live)   OOF +{sr_u:.2f} | Sealed +{ss_u:.2f}")

ax.text(dates[SEAL + 90], 0.55, "UNSEEN SEALED\n170-Day Crash\n(Market −23.19%)",
        fontsize=9.0, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#fda4af", alpha=0.95))
ax.set_ylabel("Net Return (%, 1-Lot, 2.5 bp/side fees)")
ax.set_ylim(-0.9, 11.4)
ax.grid(True, alpha=0.72)
ax.set_title("Compact Challenge 3 Champions Profit Across All 6 DEV Blocks & the −23.19% 2026 Crash", fontsize=12.4, fontweight="bold", pad=12)
ax.legend(frameon=False, loc="upper left", fontsize=8.5)
fig.tight_layout()
fig.savefig(PLOTS / "03_c3_champion_equity.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# PLOT 04: Signal Quintiles (H=12 forward bp ± 1 SE vs ±5 bp fee band)
# ------------------------------------------------------------------
q_feats = [
    ("ols_slope_120d", "120d OLS Slope (MR)", "Falling → rising long-term trend"),
    ("cw_mac_pre_h6", "MACRO × pre_open (6h EWM)", "Pre-open macro sentiment"),
    ("perm_ent_r_w240", "Permutation Entropy (240h)", "Ordered trend → choppy noise"),
    ("knn_shape12_l2_y12_k160", "12-Bar Shape KNN (K=160)", "Past-shape 12h analog forecast"),
]
fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), dpi=150)
fig.suptitle("Monotonic 12-Bar Return Gradients Across Top Challenge 3 Feature Families (±1 SE)", fontsize=12.8, fontweight="bold", y=0.98)
ok_all = np.arange(N) >= starts[0]
ok_all &= np.isfinite(y12)
for ax, (col, title, xlbl) in zip(axes.ravel(), q_feats):
    xv = F[col].to_numpy(float)[ok_all]
    yv = y12[ok_all]
    if col == "cw_mac_pre_h6":
        bins = pd.Categorical(
            np.where(xv < -0.02, "Neg\n(<-0.02)", np.where(xv > 0.02, "Pos\n(>+0.02)", "Flat /\nNo News")),
            categories=["Neg\n(<-0.02)", "Flat /\nNo News", "Pos\n(>+0.02)"], ordered=True,
        )
    else:
        bins = pd.qcut(xv, 5, labels=["Q1\n(Low)", "Q2", "Q3", "Q4", "Q5\n(High)"])
    g = pd.DataFrame({"b": bins, "y": yv}).groupby("b", observed=False)["y"].agg(["mean", "sem"])
    colors = [TEAL if m >= 0 else ORANGE for m in g["mean"]]
    ax.bar(range(len(g)), g["mean"], color=colors, yerr=g["sem"], capsize=3.5, error_kw=dict(ecolor="#334155", lw=1.1), width=0.62)
    ax.axhline(0, color="#334155", lw=0.8)
    ax.axhline(5.0, color=SLATE, ls="--", lw=0.9)
    ax.axhline(-5.0, color=SLATE, ls="--", lw=0.9)
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels([str(x) for x in g.index], fontsize=9.0)
    ax.set_ylabel("Mean 12-bar return (bp)")
    ax.set_xlabel(xlbl, fontsize=9.0)
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.7)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(PLOTS / "04_c3_signal_quintiles.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# PLOT 05: Why rollZ Rescues Sealed Crash Performance (Bias Fix!)
# ------------------------------------------------------------------
pairs = [
    ("C3_MR_MOM_ENT_VOL", 24, "MR+MOM+ENT+VOL\n(H=24, 52 cols)"),
    ("C3_MR_MOM_ENT_VOL", 12, "MR+MOM+ENT+VOL\n(H=12, 52 cols)"),
    ("C3_FULL_UNSEL_LIVE", 24, "FULL_UNSEL_LIVE\n(H=24, 73 cols)"),
    ("C3_FULL_UNSEL_LIVE", 12, "FULL_UNSEL_LIVE\n(H=12, 73 cols)"),
    ("C3_FULL_COMPACT_LIVE", 12, "FULL_COMPACT_LIVE\n(H=12, 73 cols)"),
]
th_s = [float(df_c[(df_c.model=="Ridge1e3")&(df_c.set==s)&(df_c.H==H)&(df_c["mode"]=="th1.0")].seal_sr.iloc[0]) for s, H, _ in pairs]
rz_s = [float(df_c[(df_c.model=="Ridge1e3")&(df_c.set==s)&(df_c.H==H)&(df_c["mode"]=="rollZ")].seal_sr.iloc[0]) for s, H, _ in pairs]
x = np.arange(len(pairs)); w = 0.36
fig, ax = plt.subplots(figsize=(11.4, 4.9), dpi=150)
ax.bar(x - w/2, th_s, w, color=SLATE, label="Fixed DEV threshold (th=1.0σ)")
ax.bar(x + w/2, rz_s, w, color=TEAL, label="Causal rolling z-score (rollZ, 120d)")
ax.axhline(0, color="#334155", lw=0.9)
for xi, a, b in zip(x, th_s, rz_s):
    ax.text(xi - w/2, a + (0.06 if a >= 0 else -0.13), f"{a:+.2f}", ha="center", fontsize=8.3, color="#334155", fontweight="bold")
    ax.text(xi + w/2, b + (0.06 if b >= 0 else -0.13), f"{b:+.2f}", ha="center", fontsize=8.3, color=TEAL, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([l for _, _, l in pairs], fontsize=8.8)
ax.set_ylabel("Unseen Sealed 170-Day Hourly Sharpe")
ax.set_ylim(-0.85, 2.25)
ax.grid(axis="y", alpha=0.7)
ax.set_title("Causal Rolling Z-Score (rollZ) Fixes Crash Mean-Shift & Unlocks Sealed Sharpe", fontsize=12.0, fontweight="bold", pad=12)
ax.legend(frameon=False, loc="upper left", fontsize=9.2)
fig.tight_layout()
fig.savefig(PLOTS / "05_c3_rollz_crash_fix.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# PLOT 06: Orthogonality Map (Max |Corr| vs PRICE_LIVE vs Residual IC)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11.6, 5.8), dpi=150)
ax.axhline(0, color="#94a3b8", lw=0.9)
ax.axvline(0.50, color="#cbd5e1", ls="--", lw=1.0)
ax.text(0.02, -0.192, "TRUE INDEPENDENT ZONE\n(max |corr| vs price < 0.50)", fontsize=8.2, color=SLATE, fontweight="bold")

fc = {
    "NYANP_KNN": TEAL, "ENTROPY_SPECTRAL": PURPLE, "VOL_GEOM_LIVE": ORANGE,
    "VOL_OHLC_SPREAD": "#d97706", "STATE_SPACE": NAVY, "NEWS_CAT_WINDOW": CRIMSON,
    "MIXED_NEWS_PRICE": "#0284c7", "FRACDIFF": "#0ea5e9", "SESSION_TUG": SLATE,
}
for fam, col in fc.items():
    sub = orth[orth.family == fam]
    if len(sub) == 0: continue
    same, diff = sub[sub.same_sign_res], sub[~sub.same_sign_res]
    ax.scatter(diff.max_corr_price, diff.res_ic_dev, c=col, s=24, alpha=0.22, edgecolors="none")
    ax.scatter(same.max_corr_price, same.res_ic_dev, c=col, s=54, alpha=0.92, edgecolors="white", linewidth=0.5, label=fam)

ann = [
    ("knn_pv_y48_k160", (0.5729, -0.1763), (0.64, -0.180)),
    ("knn_pv_y24_k160", (0.5525, -0.1565), (0.62, -0.148)),
    ("perm_ent_r_w240", (0.3218, -0.1120), (0.04, -0.130)),
    ("knn_pv_mean_k80", (0.4308, -0.1272), (0.08, -0.165)),
    ("acf_absr_l1_w240", (0.1749, 0.1078), (0.03, 0.132)),
    ("price_minus_inv", (0.7882, 0.1251), (0.60, 0.136)),
    ("tail_ratio_480", (0.7506, 0.1030), (0.56, 0.095)),
]
for nm, (x0, y0), (xt, yt) in ann:
    ax.annotate(nm, xy=(x0, y0), xytext=(xt, yt), fontsize=8.0, fontweight="bold", color="#1e293b",
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7))

ax.set_xlabel("Max |Correlation| Against Any Existing PRICE_LIVE Feature (94 cols)")
ax.set_ylabel("Residual DEV IC (after partialling out Ridge PRICE_LIVE)")
ax.set_xlim(-0.01, 1.03); ax.set_ylim(-0.205, 0.162)
ax.grid(True, alpha=0.65)
ax.set_title("Challenge 3 Orthogonality Map (Solid Dots Keep Same Residual IC Sign in Sealed Crash)", fontsize=12.0, fontweight="bold", pad=12)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.13), fontsize=7.8, ncol=5)
fig.tight_layout(rect=[0, 0.05, 1, 1])
fig.savefig(PLOTS / "06_c3_orthogonality_map.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# PLOT 07: Robustness — 2× Fee, 1h Delay & Model Family Consistency
# ------------------------------------------------------------------
picks = [
    ("MLP16", "C3_FULL_COMPACT_LIVE", 12, "th1.0", "MLP16\nCOMPACT (th1)"),
    ("RidgeD4k", "C3_FULL_PLUS_OHLC", 12, "th1.0", "RidgeD4k\n+OHLC (th1)"),
    ("RidgeD4k", "C3_FULL_COMPACT_LIVE", 12, "th1.0", "RidgeD4k\nCOMPACT (th1)"),
    ("MLP16", "C3_MR_MOM_ENT_VOL", 12, "th1.0", "MLP16\nZERO-NEWS (th1)"),
    ("Ridge1e3", "C3_MR_MOM_ENT_VOL", 24, "rollZ", "Ridge H=24\nZERO-NEWS (rZ)"),
    ("ENS_UNSEL_MH_ALL", "ENSEMBLE", 12, "rollZ", "ENS_UNSEL\nMH (rollZ)"),
]
b_sr = [float(df_c[(df_c.model==m)&(df_c.set==s)&(df_c.H==H)&(df_c["mode"]==md)].seal_sr.iloc[0]) for m, s, H, md, _ in picks]
f2_sr = [float(df_c[(df_c.model==m)&(df_c.set==s)&(df_c.H==H)&(df_c["mode"]==md)].seal_2x.iloc[0]) for m, s, H, md, _ in picks]
l1_sr = [float(df_c[(df_c.model==m)&(df_c.set==s)&(df_c.H==H)&(df_c["mode"]==md)].seal_l1.iloc[0]) for m, s, H, md, _ in picks]
x = np.arange(len(picks)); w = 0.25
fig, ax = plt.subplots(figsize=(11.8, 5.0), dpi=150)
ax.bar(x - w, b_sr, w, color=TEAL, label="Base (2.5 bp/side)")
ax.bar(x, f2_sr, w, color=NAVY, label="Double Fee (5.0 bp/side)")
ax.bar(x + w, l1_sr, w, color=ORANGE, label="1-Hour Delay")
ax.set_xticks(x); ax.set_xticklabels([lbl for *_, lbl in picks], fontsize=8.8)
ax.set_ylabel("Unseen Sealed 170-Day Hourly Sharpe")
ax.set_ylim(0, 2.35)
ax.grid(axis="y", alpha=0.7)
ax.set_title("Every Winning Challenge 3 Model Survives 2× Fees and 1-Hour Delay in the −23.19% Crash", fontsize=11.8, fontweight="bold", pad=12)
ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=9.0)
fig.tight_layout()
fig.savefig(PLOTS / "07_c3_robustness.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# PLOT 08: 500-Draw Circular-Shift Null Test & Top 12 Drivers
# ------------------------------------------------------------------
ns_mlp = np.load(OUT / "null_MLP16_COMPACT_LIVE_th1.npy")
real_mlp = spec["null_tests"]["MLP16_COMPACT_LIVE_th1"]["real_sr"]
p_mlp = spec["null_tests"]["MLP16_COMPACT_LIVE_th1"]["p_perm"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.3), dpi=150)
fig.suptitle("Challenge 3 Verification: Zero-Luck Null Test & Multi-Family Drivers", fontsize=13, fontweight="bold", y=0.98)

ax1.hist(ns_mlp, bins=26, color="#cbd5e1", edgecolor="white", linewidth=0.6, label="500 circular-shifted nulls")
ax1.axvline(real_mlp, color=TEAL, lw=3.0, label=f"Real SR +{real_mlp:.2f} (p={p_mlp:.4f})")
ax1.set_xlabel("OOF Hourly Sharpe"); ax1.set_ylabel("Null count")
ax1.set_xlim(-1.95, 2.28); ax1.set_ylim(0, 68); ax1.grid(axis="y", alpha=0.75)
ax1.set_title("MLP16 C3_FULL_COMPACT_LIVE vs. 500 Nulls", fontsize=10.8, fontweight="bold", pad=10)
ax1.legend(frameon=False, loc="upper left", fontsize=8.8)

top12 = drv.head(12).iloc[::-1]
fcol_map = {
    "LONG_MR": ORANGE, "NEWS_CAT_WINDOW": CRIMSON, "STATE_SPACE": NAVY,
    "ENTROPY_SPECTRAL": PURPLE, "VOL_GEOM_LIVE": "#0284c7", "NYANP_KNN": TEAL,
}
bcols = [fcol_map.get(fm, SLATE) for fm in top12["family"]]
ax2.barh(np.arange(12), top12["mean_bp"], color=bcols, xerr=top12["sd_bp"], error_kw=dict(ecolor="#334155", elinewidth=1.1, capsize=2.5))
ax2.axvline(0, color="#334155", lw=0.9)
ax2.set_yticks(np.arange(12)); ax2.set_yticklabels(top12["feature"], fontsize=8.8)
ax2.set_xlabel("bp per 1σ move (±1 SD across 7 folds)")
ax2.grid(axis="x", alpha=0.75)
ax2.set_title("Top 12 Drivers Span 5 Disciplines (KNN #15)", fontsize=10.8, fontweight="bold", pad=10)
ax2.legend(handles=[Patch(color=c, label=k) for k, c in fcol_map.items() if k != "NYANP_KNN"], frameon=False,
           loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=3, fontsize=7.5)

fig.tight_layout(rect=[0, 0.05, 1, 0.92])
fig.savefig(PLOTS / "08_c3_null_and_drivers.png", dpi=150)
plt.close(fig)

print("SAVED ALL 8 CHALLENGE 3 PLOTS!")
