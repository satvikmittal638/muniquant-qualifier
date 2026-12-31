"""Visual diagnostics from the offline Challenge 5 runs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .prelaunch import OUT


def main():
    navy = "#153c62"
    teal = "#008477"
    gold = "#bd661e"
    ink = "#183044"
    palette = [navy, teal, gold]
    tags = ["armed", "against_all", "no_fade"]
    labels = ["Armed strategy", "News-filtered reversals", "No reversals"]
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#d5dfe6",
            "axes.labelcolor": ink,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
            "axes.titlesize": 13,
            "font.size": 10.5,
        }
    )
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(13.8, 8.6))
    fig.subplots_adjust(left=0.072, right=0.966, bottom=0.128, top=0.795, hspace=0.52, wspace=0.32)
    fig.text(
        0.07,
        0.94,
        "Challenge 5   /   What survives a different market path?",
        fontsize=21,
        fontweight="bold",
    )
    fig.text(
        0.07,
        0.901,
        "170 trading days per run    •    2,040 hourly equity returns    •    2.5 bp per side unless stressed    •    Replays and simulations only",
        fontsize=11,
    )
    for ax in (a, b, c, d):
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="x" if ax == d else "y", color="#e3eaef")
    hist = pd.read_csv(OUT / "origins.csv", index_col=0)
    a.set_title("A    Historical Sharpe on intact windows", loc="left")
    a.set_ylabel("Annualized Sharpe")
    for i, name in enumerate(["keep_every", "all", "skip_every"]):
        v = hist.loc[name, ["1056", "1226", "1396"]].values
        bars = a.bar(
            np.arange(3) + (i - 1) * 0.255, v, width=0.235, color=palette[i], label=labels[i]
        )
        a.bar_label(bars, fmt="%.2f", fontsize=9, padding=4)
    a.set_xticks(np.arange(3), ["Jan–Aug 2025", "Sep 2025–Apr 2026", "Apr–Dec 2026"])
    a.set_ylim(0, 5.2)
    fig.legend(
        *a.get_legend_handles_labels(),
        ncol=3,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.062, 0.887),
    )
    mc = pd.read_csv(OUT / "monte.csv")
    flows = pd.read_csv(OUT / "monte_paths.csv.gz")
    b.set_title("B    Sharpe across 5,000 joint simulations", loc="left")
    b.set_ylabel("Share of runs per bin")
    b.axvline(0, color="#7e8e99", ls="--", lw=1.2)
    sub = flows[(flows.days == 10) & (flows.scenario == "paired")]
    for i, name in enumerate(tags):
        v = sub[sub.name == name].sharpe
        b.hist(
            v,
            weights=np.full(len(v), 1 / len(v)),
            bins=np.arange(-3.5, 6.1, 0.25),
            histtype="step",
            color=palette[i],
            linewidth=2.0,
        )
    b.yaxis.set_major_formatter(PercentFormatter(1, 0))
    b.set_xlabel("Annualized Sharpe   /   10-day blocks")
    c.set_title("C    Armed bot sensitivity to block selection", loc="left")
    c.set_ylabel("Losing rounds")
    joins = pd.read_csv(OUT / "joins.csv")
    for j, (source, name, col) in enumerate(
        [
            (mc[mc.scenario == "paired"], "Random joins", navy),
            (joins[joins.days < 170], "Similar preceding week", teal),
        ]
    ):
        vals = source[source.name == "armed"].sort_values("days").loss_pct
        bars = c.bar(np.arange(3) + (j - 0.5) * 0.325, vals, width=0.31, color=col, label=name)
        c.bar_label(bars, fmt="%.1f%%", fontsize=10, padding=4)
    c.legend(frameon=False, loc="upper right")
    c.set_xticks(np.arange(3), ["5 days", "10 days", "20 days"])
    c.set_ylim(0, 31)
    c.yaxis.set_major_formatter(PercentFormatter(100, 0))
    d.set_title("D    Loss rates under market and fill stress", loc="left")
    data = mc[mc.days == 10].pivot(index="scenario", columns="name", values="loss_pct")
    p = pd.read_csv(OUT / "perturb.csv")
    data.loc["both"] = p[p.scenario == "both"].set_index("name").loss_pct
    keys = ["paired", "missed", "both", "delayed", "unlinked", "stress"]
    v = data.loc[keys, tags[:2]].values
    y = np.arange(len(keys))
    d.hlines(y, v[:, 0], v[:, 1], color="#b3c3ce", lw=2)
    for i in range(2):
        d.scatter(v[:, i], y, s=57, color=palette[i], edgecolor="white", zorder=3)
    d.set_yticks(
        y,
        [
            "Paired",
            "Missed ticks",
            "New prices + news",
            "One bar late",
            "Unlinked news",
            "Combined stress",
        ],
    )
    d.set_xlim(0, 65)
    d.set_ylim(len(keys) - 0.5, -0.5)
    d.xaxis.set_major_formatter(PercentFormatter(100, 0))
    d.set_xlabel("Losing rounds   /   10-day blocks")
    fig.text(
        0.07,
        0.037,
        "Combined stress doubles costs, delays targets by one bar and skips ticks. Each result depends on its simulation assumptions.",
        color="#496378",
        fontsize=10,
    )
    fig.savefig(OUT / "evidence.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
