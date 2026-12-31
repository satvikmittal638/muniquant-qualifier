"""Charts for the C5 follow-up, reading the test artifacts only."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .audit import OUT
from .priority import NAME


def chart():
    navy, teal, orange, grey = "#243e62", "#007865", "#bc5a2d", "#8899ac"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlecolor": navy,
            "axes.titleweight": "bold",
            "axes.labelcolor": navy,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axs = plt.subplots(3, 2, figsize=(13.8, 10.8))
    fig.subplots_adjust(top=0.88, left=0.067, right=0.97, bottom=0.083, wspace=0.22, hspace=0.60)
    fig.text(
        0.065,
        0.95,
        "Challenge 5    /    Combining the opening signal with a five-day reversal",
        color=navy,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.065,
        0.915,
        "Historical results only    •    2.5 bp per side    •    New rule selected after inspecting the entire history",
        color=navy,
        fontsize=12,
    )
    names = ["inventory", "blend_liquid", NAME]
    labels = ["Inventory only", "50/50 with volume filter", "Priority rule"]
    colors = [grey, orange, teal]
    for ax in axs.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
        ax.tick_params(length=0, pad=6)
        ax.axhline(0, c=grey, lw=0.7)
    ax = axs[0, 0]
    ax.set_title("The old pattern weakened in early 2025", loc="left", pad=10)
    d = pd.read_csv(OUT / "quarters.csv")
    ax.bar(
        range(len(d)),
        d["corr"],
        color=[grey] * 16 + [teal if v >= 0 else orange for v in d["corr"].iloc[16:]],
    )
    ax.axvline(15.5, ls="--", c=navy, lw=1)
    ax.set_ylabel("Missing score vs daily return · r")
    ax.set_xticks(np.arange(0, 24, 4), [str(k) for k in range(2021, 2027)])
    ax = axs[0, 1]
    ax.set_title("Reversal evidence depends on the starting hour", loc="left", pad=10)
    d = pd.read_csv(OUT / "origins.csv")
    for k, c in [(60, teal), (72, navy)]:
        g = d[(d.look == k) & (d.stride == 60)]
        ax.plot(g.phase, g.r, color=c, lw=2, label=f"{k}h lookback")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_xlabel("First forecast offset from Jan 1, 2025 · game hours")
    ax.set_ylabel("Past vs next 60h return · r")
    ax = axs[1, 0]
    ax.set_title("Sharpe in three separate 170-day rounds", loc="left", pad=10)
    d = pd.read_csv(OUT / "trials.csv")
    for j, k in enumerate(names):
        g = d[d.name == k]
        rect = ax.bar(
            np.arange(3) + 0.26 * (j - 1), g.sharpe, width=0.25, color=colors[j], label=labels[j]
        )
        ax.bar_label(rect, fmt="%.2f", fontsize=9, padding=2)
    ax.set_ylim(0, 4.5)
    ax.set_xticks([0, 1, 2], ["Jan ’25 – Aug ’25", "Sep ’25 – Apr ’26", "Apr ’26 – Dec ’26"])
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax = axs[1, 1]
    ax.set_title("Rolling 170-day Sharpe · windows overlap", loc="left", pad=10)
    d = pd.read_csv(OUT / "rolling.csv", parse_dates=["date"])
    for k, c in zip(names, colors, strict=True):
        g = d[d.name == k]
        ax.plot(g.date, g.sharpe, c=c, lw=1.65)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b ’%y"))
    ax.set_xlabel("Window start")
    ax = axs[2, 0]
    ax.set_title("What a missed hour costs the priority rule", loc="left", pad=10)
    d = pd.read_csv(OUT / "stress.csv")
    for j, (k, c, label) in enumerate(
        zip(
            ["base", "higher_fee", "delay", "stress"],
            [teal, navy, orange, grey],
            ["Normal", "Double fee", "1h late", "Both"],
            strict=True,
        )
    ):
        g = d[(d.name == NAME) & (d.case == k)]
        ax.bar(np.arange(3) + (j - 1.5) * 0.2, g.sharpe, width=0.19, color=c, label=label)
    ax.set_xticks([0, 1, 2], ["Round 1", "Round 2", "Round 3"])
    ax.set_ylabel("Hourly Sharpe")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax = axs[2, 1]
    ax.set_title("Estimated Sharpe gain · 95% bootstrap intervals", loc="left", pad=10)
    d = pd.read_csv(OUT / "paired.csv")
    ax.axvline(0, ls="--", color=navy, lw=1)
    for j, k in enumerate(["prefer_mh", "blend_liquid", "inventory"]):
        row = d[(d.days == 10) & (d.name == NAME) & (d.base == k)].iloc[0]
        ax.plot([row.lo, row.hi], [j, j], lw=3, c=grey)
        ax.scatter(row.change, j, c=teal, s=65, zorder=3)
        ax.text(row.change + 0.04, j + 0.10, f"{row.change:+.2f}", color=teal, weight="bold")
    ax.set_yticks([0, 1, 2], ["No risk filter", "50/50 blend", "Inventory"])
    ax.set_xlim(-1.25, 1.65)
    ax.set_ylim(-0.45, 2.6)
    ax.set_xlabel("Priority minus comparison rule")
    fig.text(
        0.065,
        0.021,
        "The three rounds use the same Challenge 5 market. The intervals resample 10-day blocks and exclude uncertainty from choosing the strategy.",
        fontsize=10,
        color=navy,
    )
    fig.savefig(OUT / "comparison.png", dpi=108)
    plt.close(fig)


if __name__ == "__main__":
    chart()
