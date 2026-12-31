"""Generate a visual audit of C5, plus overlapping-window statistics."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from harness.metrics import sharpe

from .data import DAYS, OUT, load
from .diagnostics import inventory
from .research import calendar, plans, run
from .validation import STARTS


def main():
    b, n, y, a = load(DAYS)
    q = {"pair_high": plans(b, n, a)["pair_high"], "inventory_only": inventory(n, a)}
    windows = []
    combined = []
    colors = ["#ac5828", "#007d72"]
    names = ["Supply + inventory · frozen", "Inventory alone · exploratory"]
    navy = "#193757"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlecolor": navy,
            "axes.labelcolor": navy,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axs = plt.subplots(3, 2, figsize=(13.7, 10.5))
    fig.subplots_adjust(hspace=0.62, wspace=0.20, top=0.865, bottom=0.088, left=0.068, right=0.97)
    fig.text(
        0.065,
        0.948,
        "Challenge 5   /   What survived the change in the market?",
        color=navy,
        fontsize=20,
        weight="bold",
    )
    for i in range(2):
        fig.text(
            0.065 + i * 0.254, 0.909, "●  " + names[i], color=colors[i], fontsize=12, weight="bold"
        )
    fig.text(
        0.61,
        0.909,
        "Historical simulation    /    25 tonnes    /    2.5 bp per side",
        color=navy,
        fontsize=10,
    )
    for ax in axs.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
        ax.axhline(0, color="#8090a2", lw=0.75)
        ax.tick_params(length=0, pad=6)
    ax = axs[0, 0]
    ax.set_title("The old weekday signal faded in late 2024", loc="left", pad=12)
    raw = calendar(a)
    z = pd.Series(y.sum(1) * raw, index=a.index)[raw != 0].rolling(60).mean()
    ax.plot(z.index, z, color=navy)
    ax.axvline(a.index[1056], ls="--", c=navy, alpha=0.6)
    ax.set_ylabel("60 active days · mean gross bp")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax = axs[0, 1]
    ax.set_title("Net profit across the most recent 510 days", loc="left", pad=12)
    ax.set_ylabel("Cumulative USD")
    ax.axvspan(340, 510, color="#dce4ee", alpha=0.65)
    ax.text(347, 450, "Final 170 days", color=navy, fontsize=9)
    ax.axvline(170, c=navy, lw=0.75, alpha=0.4)
    ax.set_xticks([0, 85, 170, 255, 340, 425, 510])
    for j, (name, target) in enumerate(q.items()):
        sims = [run(b, target, i) for i in STARTS]
        x = np.concatenate([np.diff(s.equity[::12]) for s in sims])
        ax.step(np.arange(511), np.r_[0, x.cumsum()], where="post", color=colors[j], lw=1.85)
        combined.append(
            dict(
                rule=name,
                net=sum(x),
                hits=sum(x > 0),
                trades=sum(s.trades for s in sims),
                fees=sum(s.fees for s in sims),
                pooled_sharpe=sharpe(np.concatenate([s.returns for s in sims])),
                without_three_best=x.sum() - np.sort(x)[-3:].sum(),
            )
        )
        for start in range(1056, 1397):
            sim = run(b, target, start)
            windows.append(
                dict(
                    rule=name,
                    start=a.index[start],
                    end=a.index[start + 169],
                    net=sim.equity[-1] - 1e6,
                    sharpe=sharpe(sim.returns),
                    trades=sim.trades,
                )
            )
    windows = pd.DataFrame(windows)
    windows.to_csv(OUT / "rolling.csv", index=False)
    pd.DataFrame(combined).to_csv(OUT / "pooled.csv", index=False)
    for ax, k, title in [
        (axs[1, 0], "sharpe", "Rolling 170-day Sharpe"),
        (axs[1, 1], "trades", "Completed trades per 170 days"),
    ]:
        ax.set_title(title, loc="left", pad=12)
        for j, name in enumerate(q):
            f = windows[windows.rule == name]
            ax.plot(f.end, f[k], lw=1.65, color=colors[j])
        if k == "trades":
            ax.axhline(8, c=navy, ls=":", lw=1.25)
            ax.text(f.end.iloc[2], 4.2, "8-trade minimum", color=navy, fontsize=9)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b ’%y"))
        ax.set_xlabel("End of window · overlapping observations")
    df = pd.read_csv(OUT / "diagnostic_windows.csv")
    ax = axs[2, 0]
    ax.set_title("Timing risk in the final 170 days", loc="left", pad=12)
    for j, name in enumerate(q):
        g = df[(df.rule == name) & (df.start == 1396)].set_index("scenario")
        vals = g.loc[["base", "double", "late_exit", "late_both"], "sharpe"]
        rect = ax.bar(np.arange(4) + 0.19 * (2 * j - 1), vals, width=0.37, color=colors[j])
        ax.bar_label(rect, fmt="%.2f", fontsize=9, padding=3)
    ax.set_ylim(-2.8, 3.9)
    ax.set_xticks(range(4), ["Normal", "2× fee", "Exit late", "Both late"])
    ax.set_ylabel("Hourly Sharpe")
    ax = axs[2, 1]
    ax.set_title("Inventory alone worked only in the recent period", loc="left", pad=12)
    g = df[(df.rule == "inventory_only") & (df.scenario == "base")]
    ax.bar(np.arange(9), g.sharpe, color=["#95a7b9"] * 6 + [colors[1]] * 3)
    ax.set_xticks(range(9), [d.strftime("%b\n%Y") for d in pd.to_datetime(g["first"])], fontsize=9)
    ax.set_ylabel("Hourly Sharpe")
    fig.text(
        0.065,
        0.018,
        "Each simulation starts flat with $1 million. The inventory-only rule was chosen after the final window was inspected. Late orders move by one game hour.",
        fontsize=10,
        color=navy,
    )
    fig.savefig(OUT / "evidence.png", dpi=118)
    plt.close(fig)


if __name__ == "__main__":
    main()
