"""Generate visual diagnostics inside challenges/challenge_04/research/v2/sprint/ (offline, single-threaded)."""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MPLBACKEND"] = "Agg"

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from challenges.challenge_04.lab.tapes import books
from challenges.challenge_04.lab.search import paths, sr
from challenges.challenge_04.research.v2.sprint.eval_sprint import build_variants

OUT_DIR = Path(__file__).resolve().parent
plt.rcParams.update({
    "figure.facecolor": "#0f1419",
    "axes.facecolor": "#151b23",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#b1bac4",
    "ytick.color": "#b1bac4",
    "grid.color": "#262d36",
    "grid.linewidth": 0.7,
    "legend.facecolor": "#151b23",
    "legend.edgecolor": "#30363d",
    "font.size": 9.5,
})

FOLD_BOUNDS_D = [i * 170 for i in range(1, 9)]  # within 1530d (after 36d warmup)
COLORS = {
    "H7_conflict_override": "#3fb950",
    "H3_minus_dm": "#58a6ff",
    "H2_tg_aligned_boost": "#d2a8ff",
    "H5_macr_trad": "#f0883e",
    "H6_ener_int_l1": "#39c5cf",
    "H9_supp_aft_pair_trap": "#f85149",
    "H4_minus_supp_phys": "#79c0ff",
}
LABELS = {
    "H7_conflict_override": "H7 conflict override",
    "H3_minus_dm": "H3 −dm (PHYS open)",
    "H2_tg_aligned_boost": "H2 tg_aligned boost",
    "H5_macr_trad": "H5 MACR×TRAD",
    "H6_ener_int_l1": "H6 ENER_int− (t−1)",
    "H9_supp_aft_pair_trap": "H9 SUPP_aft pair (trap)",
}


def daily_pnl_usd(b, q, fee=2.5, delay=1):
    """Exact net PnL in USD per bar reshaped to (1530, 12), matching challenges.challenge_04.lab.search.paths."""
    r = paths(b, q, fee, delay)[0]  # (9, 2040) fractional return on equity
    # Also compute additive log/bps return for clean cumulative comparison
    bps = r.reshape(1530, 12).sum(axis=1) * 1e4  # daily sum of hourly net returns in bp
    return r.reshape(1530, 12), bps


def add_fold_lines(ax, x_dates, show_labels=False):
    for i, d_idx in enumerate(FOLD_BOUNDS_D):
        dt = x_dates[d_idx]
        lw = 1.3 if i in (5, 7) else 0.7
        col = "#ffa657" if i == 5 else ("#ff7b72" if i == 7 else "#30363d")
        ls = "--" if i in (5, 7) else ":"
        ax.axvline(dt, color=col, lw=lw, ls=ls, alpha=0.85, zorder=1)
        if show_labels:
            mid = x_dates[max(0, d_idx - 85)]
            ax.text(mid, 0.96, f"F{i+1}", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7.8, color="#8b949e")
    if show_labels:
        mid = x_dates[min(len(x_dates) - 1, 8 * 170 + 85)]
        ax.text(mid, 0.96, "F9", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.8, color="#ff7b72", fontweight="bold")
    # Shade F7-F8 and F9 lightly
    ax.axvspan(x_dates[6 * 170], x_dates[8 * 170], color="#ffa657", alpha=0.04, zorder=0)
    ax.axvspan(x_dates[8 * 170], x_dates[-1], color="#ff7b72", alpha=0.07, zorder=0)


def plot_1_cum_incremental(data):
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.8), sharex="col")
    pick = list(LABELS.keys())

    for col, (name, args) in enumerate(data.items()):
        b, n, f, r = args
        dates = f.index[36:]  # 1530 days
        q = build_variants(*args)
        _, base_bps_l1 = daily_pnl_usd(b, q["strong.capped"], 2.5, 1)
        _, base_bps_s5 = daily_pnl_usd(b, q["strong.capped"], 5.0, 1)

        # Row 0: Full cumulative incremental bp (late 2.5bp, L1)
        ax = axes[0, col]
        add_fold_lines(ax, dates, show_labels=True)
        ax.axhline(0, color="#8b949e", lw=0.8, alpha=0.7)
        for k in pick:
            _, kb = daily_pnl_usd(b, q[k], 2.5, 1)
            cum = np.cumsum(kb - base_bps_l1)
            lw = 2.0 if k in ("H7_conflict_override", "H3_minus_dm", "H9_supp_aft_pair_trap") else 1.4
            ls = "--" if k == "H9_supp_aft_pair_trap" else "-"
            ax.plot(dates, cum, color=COLORS[k], lw=lw, ls=ls, label=LABELS[k])
        ax.set_title(f"{name}: Cumulative Δ Return vs strong.capped (2.5 bp, lag 1)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Cum Δ return (bp)" if col == 0 else "")
        ax.grid(True, alpha=0.35)
        if col == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.56), fontsize=7.6, ncol=2, framealpha=0.88)

        # Row 1: Zoomed F7-F9 (latest 510d), re-zeroed at F7 start, 5bp stress lag 1
        ax2 = axes[1, col]
        z0 = 6 * 170
        zdates = dates[z0:]
        ax2.axvline(dates[8 * 170], color="#ff7b72", lw=1.4, ls="--", label="F9 start (last 170d)")
        ax2.axvspan(dates[8 * 170], dates[-1], color="#ff7b72", alpha=0.07)
        ax2.axhline(0, color="#8b949e", lw=0.8, alpha=0.7)
        for k in pick:
            _, kb = daily_pnl_usd(b, q[k], 5.0, 1)
            cum = np.cumsum((kb - base_bps_s5)[z0:])
            lw = 2.1 if k in ("H7_conflict_override", "H3_minus_dm", "H9_supp_aft_pair_trap") else 1.4
            ls = "--" if k == "H9_supp_aft_pair_trap" else "-"
            ax2.plot(zdates, cum, color=COLORS[k], lw=lw, ls=ls, label=LABELS[k])
        ax2.set_title(f"{name}: Zoom Latest 510d (F7–F9) Cum Δ Return (5 bp stress, lag 1)", fontsize=10.5, fontweight="bold")
        ax2.set_ylabel("Cum Δ return (bp)" if col == 0 else "")
        ax2.grid(True, alpha=0.35)
        ax2.text(0.015, 0.04, "Orange: F7 start (2025+)  |  Red: F9 (last 170d)",
                 transform=ax2.transAxes, fontsize=7.8, color="#8b949e")

    fig.suptitle("Incremental Cumulative PnL vs strong.capped Across Both Reused Histories", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "fig1_cum_incremental_pnl.png", dpi=150)
    plt.close(fig)


def rolling_mean(arr, win=170):
    s = pd.Series(arr)
    return s.rolling(win, min_periods=win // 2).mean().to_numpy()


def rolling_cond_diff(r, sig, win=170):
    """Rolling mean(r | sig>0) - mean(r | sig<0) or mean(r * sig) / mean(|sig|)."""
    sr_ = pd.Series(r * sig)
    sa_ = pd.Series(np.abs(sig))
    num = sr_.rolling(win, min_periods=60).sum()
    den = sa_.rolling(win, min_periods=60).sum().replace(0, np.nan)
    return (num / den).to_numpy()


def plot_2_rolling_regimes(data):
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 10.8), sharex=True)
    row_titles = [
        "Core Pair & Policy Signals (170d rolling signed return, bp)",
        "Collapsed Quota / Weekday Traps vs Old Baseline (170d rolling, bp)",
        "Candidate Incremental Signals: −PHYS, Conflict, MACR×TRAD (170d rolling, bp)",
    ]

    for col, (name, args) in enumerate(data.items()):
        b, n, f, r = args
        dates = f.index[36:]
        fp = f.iloc[36:]
        rp = r.iloc[36:].to_numpy(float)

        def fl(k):
            return fp[k].gt(0).astype(float).values if k in fp else np.zeros(len(fp))

        def net(cat, ws=("pre", "aft")):
            s = np.zeros(len(fp))
            for w in ws:
                if f"{cat}_{w}+" in fp:
                    s += fp[f"{cat}_{w}+"].values
                if f"{cat}_{w}-" in fp:
                    s -= fp[f"{cat}_{w}-"].values
            return np.sign(s)

        pair = fl("INVE_pre-") + fl("INVE_pre+") - 1.0
        gt = net("GEOP") * net("TRAD")
        es = np.sign(net("ENER") * net("TRAD", ["pre"]) + net("ENER") * net("GEOP", ["aft"]))
        j_minus_prev = fl("INVE_aft+") - np.r_[0, fl("INVE_int+")[:-1]]

        # Row 1 traps: sign-aligned so old Thu SUPP_aft- and Fri ENER_pre+ are both POSITIVE pre-2025
        wd = dates.dayofweek.values
        thu_supp = (wd == 3) * (1 - 2 * fl("SUPP_aft+"))   # +1 Thu no SUPP_aft+, -1 Thu SUPP_aft+
        fri_ener = (wd == 4) * (2 * fl("ENER_pre+") - 1)   # +1 Fri ENER_pre+, -1 Fri no ENER_pre+
        supp_pair_trap = -(fl("SUPP_aft+") + fl("SUPP_aft-") - 1.0)
        ener_pair = fl("ENER_pre+") + fl("ENER_pre-") - 1.0

        # Row 2 candidates
        minus_dm = -net("PHYS", ["pre", "aft"])
        tg_al = np.sign(net("TRAD", ["pre"]) * net("GEOP", ["pre"]) + net("TRAD", ["aft"]) * net("GEOP", ["aft"]))
        macr_trad = net("MACR") * net("TRAD")
        mod_base = gt + es
        conflict_sig = -((pair == 1) & (mod_base < 0)).astype(float)

        panels = [
            [
                ("INVE_pre pair", pair, "#58a6ff"),
                ("GT (GEOP×TRAD)", gt, "#d2a8ff"),
                ("sign(ET+EG)", es, "#f0883e"),
                ("INVE_aft+ − lag INVE_int+", j_minus_prev, "#3fb950"),
            ],
            [
                ("Thu × (1−2·SUPP_aft+)", thu_supp, "#f85149"),
                ("Fri × (2·ENER_pre+−1)", fri_ener, "#ffa657"),
                ("−SUPP_aft pair (H9 trap)", supp_pair_trap, "#ff7b72"),
                ("ENER_pre pair", ener_pair, "#8b949e"),
            ],
            [
                ("−PHYS open (−dm)", minus_dm, "#58a6ff"),
                ("tg_aligned", tg_al, "#d2a8ff"),
                ("MACR×TRAD", macr_trad, "#f0883e"),
                ("−conflict (pair+1, mod<0)", conflict_sig, "#3fb950"),
            ],
        ]

        short_titles = [
            "Core Links (rolling signed bp)",
            "Collapsed Weekday / Quota Traps (bp)",
            "Candidates: −dm, tg_al, MACR×TRAD, Conflict (bp)",
        ]
        for row in range(3):
            ax = axes[row, col]
            add_fold_lines(ax, dates, show_labels=(row == 0))
            ax.axhline(0, color="#8b949e", lw=0.9, alpha=0.8)
            for lbl, sig, c in panels[row]:
                ls = "--" if "trap" in lbl or "Thu" in lbl else "-"
                w = 340 if np.abs(sig).mean() < 0.08 else 170
                y = rolling_cond_diff(rp, sig, win=w)
                ax.plot(dates, y, color=c, lw=1.7, ls=ls, label=f"{lbl} ({w}d)")
            ax.set_ylabel("bp / active day" if col == 0 else "")
            ax.set_title(f"{name} — {short_titles[row]}", fontsize=10.0, fontweight="bold")
            ax.grid(True, alpha=0.35)
            if col == 0:
                ax.legend(loc="upper left" if row != 1 else "upper right", fontsize=7.5, ncol=2, framealpha=0.88)
            if row == 0:
                ax.set_ylim(-60, 120)
            elif row == 1:
                ax.set_ylim(-45, 165)
            else:
                ax.set_ylim(-75, 115)

    fig.suptitle("Rolling Signal Effects & Regime Breaks: Core Links vs Collapsed Traps vs Candidates", fontsize=13.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(OUT_DIR / "fig2_rolling_regimes.png", dpi=150)
    plt.close(fig)


def plot_3_fold_heatmap(data):
    pick = [
        "H7_conflict_override",
        "H3_minus_dm",
        "H4_minus_supp_phys",
        "H2_tg_aligned_boost",
        "H1_tg_aligned_only",
        "H5_macr_trad",
        "H6_ener_int_l1",
        "H8_tg_boost_minus_dm",
        "H10_minus_phys_int_l1",
        "H9_supp_aft_pair_trap",
    ]
    short = [
        "H7 conflict",
        "H3 −dm",
        "H4 −SUPP·PHYS",
        "H2 tg_al boost",
        "H1 tg_al only",
        "H5 MACR·TRAD",
        "H6 ENER_int− l1",
        "H8 tg_b − dm",
        "H10 −PHYS_int l1",
        "H9 SUPP pair (trap)",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 8.6), sharex=True, sharey=True)
    cases = [("late", 2.5, 1, "2.5 bp, lag 1"), ("stress", 5.0, 1, "5 bp stress, lag 1")]
    im = None
    for row, (cname, fee, delay, clbl) in enumerate(cases):
        for col, (name, args) in enumerate(data.items()):
            b = args[0]
            q = build_variants(*args)
            base_sr = sr(paths(b, q["strong.capped"], fee, delay))[0]  # (9,)
            mat = np.stack([sr(paths(b, q[k], fee, delay))[0] - base_sr for k in pick])  # (10, 9)
            ax = axes[row, col]
            im = ax.imshow(mat, cmap="RdYlGn", vmin=-0.9, vmax=0.9, aspect="auto")
            ax.set_xticks(range(9))
            ax.set_xticklabels([f"F{i+1}" for i in range(9)])
            ax.set_yticks(range(len(short)))
            ax.set_yticklabels(short)
            # Highlight boundaries between F6|F7 and F8|F9
            ax.axvline(5.5, color="#ffa657", lw=2.0)
            ax.axvline(7.5, color="#ff7b72", lw=2.0)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    v = mat[i, j]
                    tcol = "#f8fafc" if abs(v) >= 0.58 else "#0d1117"
                    ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5, color=tcol, fontweight="bold" if abs(v) >= 0.25 else "normal")
            ax.set_title(f"{name} — ΔSharpe vs strong.capped ({clbl})", fontsize=10.5, fontweight="bold")
            if row == 1:
                ax.set_xlabel("170-day fold  (orange = F7 / 2025+ start,  red = F9 / last 170d)")

    cbar_ax = fig.add_axes([0.925, 0.16, 0.015, 0.68])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Δ Hourly Sharpe vs strong.capped")
    fig.suptitle("Fold-by-Fold ΔSharpe Heatmap Across Both Tapes (F1–F9)", fontsize=13.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.12, right=0.91, top=0.91, bottom=0.08, hspace=0.18, wspace=0.08)
    fig.savefig(OUT_DIR / "fig3_fold_delta_heatmap.png", dpi=150)
    plt.close(fig)


def plot_4_intraday_timing_and_phys(data):
    """Explain WHY H3_minus_dm differs sharply between L0 and L1, and inspect hourly profiles."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.3))
    hours = np.arange(12)  # 08:00..19:00

    for col, (name, args) in enumerate(data.items()):
        b, n, f, r = args
        op = b.open.values[432:].reshape(9, 170, 12)
        cl = b.close.values[432:].reshape(9, 170, 12)
        bar_bp = (cl / op - 1.0) * 1e4  # (9, 170, 12)
        fp = f.iloc[36:]

        def fl(k):
            return fp[k].gt(0).astype(float).values if k in fp else np.zeros(len(fp))

        def net(cat, ws=("pre", "aft")):
            s = np.zeros(len(fp))
            for w in ws:
                if f"{cat}_{w}+" in fp:
                    s += fp[f"{cat}_{w}+"].values
                if f"{cat}_{w}-" in fp:
                    s -= fp[f"{cat}_{w}-"].values
            return np.sign(s)

        dm = net("PHYS", ["pre", "aft"]).reshape(9, 170)
        pair = (fl("INVE_pre-") + fl("INVE_pre+") - 1.0).reshape(9, 170)
        gt = (net("GEOP") * net("TRAD")).reshape(9, 170)
        es = np.sign(net("ENER") * net("TRAD", ["pre"]) + net("ENER") * net("GEOP", ["aft"])).reshape(9, 170)
        conflict = ((pair == 1) & ((gt + es) < 0)).astype(float)

        # Row 0: Cumulative intraday return (bp) of -dm across F1-6, F7-8, F9 (from bar 0 vs bar 1!)
        ax = axes[0, col]
        ax.axhline(0, color="#8b949e", lw=0.8)
        for lbl, fsl, c, ls in [
            ("F1–F6 (1020d)", slice(0, 6), "#8b949e", ":"),
            ("F7–F8 (340d, prior 2025+)", slice(6, 8), "#58a6ff", "-"),
            ("F9 (last 170d)", slice(8, 9), "#ff7b72", "-"),
        ]:
            d_sub = -dm[fsl].ravel()
            r_sub = bar_bp[fsl].reshape(-1, 12)
            mask = d_sub != 0
            prof = (r_sub[mask] * d_sub[mask, None]).mean(axis=0)
            ax.plot(hours, np.cumsum(prof), marker="o", ms=4.5, lw=2.0, ls=ls, color=c, label=f"{lbl} (n={mask.sum()})")
        ax.axvline(0.5, color="#ffa657", lw=1.1, ls="--", alpha=0.8)
        ax.text(0.58, 0.92, "lag 1 enters here →", transform=ax.get_xaxis_transform(), fontsize=7.6, color="#ffa657", va="top")
        ax.set_xticks(hours)
        ax.set_xticklabels([f"{8+h:02d}" for h in hours])
        ax.set_title(f"{name}: Intraday Cum Path of −dm (−PHYS open), bp", fontsize=10.3, fontweight="bold")
        ax.set_ylabel("Cum gross bp" if col == 0 else "")
        ax.grid(True, alpha=0.35)
        ax.legend(loc="best", fontsize=7.8)

        # Row 1: Delay sensitivity (lag 0, 1, 2, 3) on r510 (F7-F9) and prior (F1-F8) Sharpe delta vs strong.capped
        ax2 = axes[1, col]
        q = build_variants(*args)
        delays = [0, 1, 2, 3]
        ax2.axhline(0, color="#8b949e", lw=0.8)
        for k, c, ls in [
            ("H7_conflict_override", "#3fb950", "-"),
            ("H3_minus_dm", "#58a6ff", "-"),
            ("H2_tg_aligned_boost", "#d2a8ff", "-"),
            ("H5_macr_trad", "#f0883e", "-"),
            ("H9_supp_aft_pair_trap", "#f85149", "--"),
        ]:
            d_pri, d_510 = [], []
            for dly in delays:
                bp_base = paths(b, q["strong.capped"], 2.5, dly)
                bp_k = paths(b, q[k], 2.5, dly)
                d_pri.append(sr(bp_k[:, :8].reshape(1, -1))[0] - sr(bp_base[:, :8].reshape(1, -1))[0])
                d_510.append(sr(bp_k[:, 6:].reshape(1, -1))[0] - sr(bp_base[:, 6:].reshape(1, -1))[0])
            ax2.plot(delays, d_510, marker="o", lw=2.0, ls=ls, color=c, label=f"{LABELS[k]} (F7–F9)")
            ax2.plot(delays, d_pri, marker="x", ms=5, lw=1.0, ls=":", color=c, alpha=0.65)
        ax2.set_xticks(delays)
        ax2.set_xticklabels([f"lag {d}" for d in delays])
        ax2.set_title(f"{name}: ΔSharpe by Delay (2.5 bp; solid=F7–9, dot=F1–8)", fontsize=9.9, fontweight="bold")
        ax2.set_ylabel("Δ Hourly Sharpe" if col == 0 else "")
        ax2.grid(True, alpha=0.35)
        if col == 0:
            ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), fontsize=7.3, ncol=2, framealpha=0.88)

    fig.suptitle("Execution Timing Diagnostic: Why Lag 1 Shifts −dm & Delay Sensitivity", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "fig4_timing_and_phys_path.png", dpi=150)
    plt.close(fig)


def main():
    data = books()
    plot_1_cum_incremental(data)
    plot_2_rolling_regimes(data)
    plot_3_fold_heatmap(data)
    plot_4_intraday_timing_and_phys(data)
    print("Generated 4 plots in", OUT_DIR)


if __name__ == "__main__":
    main()
