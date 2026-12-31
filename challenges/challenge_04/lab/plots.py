import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .tapes import OUT, books

colors = ["#bb411f", "#8a6aa4", "#1853a1", "#008874"]


def panels():
    fig, ax = plt.subplots(4, 2, figsize=(13, 11), constrained_layout=True)
    for j, (name, (b, _n, f, r)) in enumerate(books().items()):
        ret = pd.DataFrame(
            (b.close.values.reshape(-1, 12) / b.open.values[::12, None] - 1) * 10000,
            index=f.index,
            columns=np.arange(8, 20),
        )
        ax[0, j].set_title(name + "   •   170-day trailing gross payoff, bp per active day")
        for label, sgn, m, c in [
            ("Thu supply", 1 - 2 * (f["SUPP_aft+"] > 0), f.index.dayofweek == 3, colors[1]),
            ("Fri energy", 2 * (f["ENER_pre+"] > 0) - 1, f.index.dayofweek == 4, colors[0]),
            ("Morning negative", 2 * (f["INVE_pre-"] > 0) - 1, f.index.dayofweek >= 0, colors[2]),
            ("Morning positive", 2 * (f["INVE_pre+"] > 0) - 1, f.index.dayofweek >= 0, colors[3]),
        ]:
            q = (r * sgn).where(m).rolling(170, min_periods=30).mean().iloc[169:]
            ax[0, j].plot(q, label=label, color=c, lw=1.4)
        ax[0, j].legend(ncol=2, fontsize=8)
        ids = (f["INVE_pre-"] > 0) * 2 + (f["INVE_pre+"] > 0)
        for row, frm in enumerate([ret.iloc[:-510], ret.iloc[-510:]], 1):
            for k, label in enumerate(["Neither", "Positive only", "Negative only", "Both"]):
                piece = frm[ids.loc[frm.index] == k]
                ax[row, j].plot(
                    frm.columns,
                    piece.mean(),
                    label=f"{label} ({len(piece)})",
                    color=colors[k],
                    marker=".",
                    lw=2,
                )
            ax[row, j].legend(ncol=2, fontsize=8, loc="lower left")
            ax[row, j].set_title(
                ("Early" if row == 1 else "Latest 510 days")
                + "   •   mean cumulative bp by morning inventory labels"
            )
            ax[row, j].set_xticks(frm.columns)
        recent = ret.iloc[-510:].diff(axis=1)
        recent[8] = ret.iloc[-510:][8]
        corr = recent.corr().to_numpy(copy=True)
        np.fill_diagonal(corr, 0)
        ax[3, j].imshow(corr, cmap="RdBu", vmin=-0.15, vmax=0.15, aspect="auto")
        ax[3, j].set_xticks(range(12), recent.columns)
        ax[3, j].set_yticks(range(12), recent.columns)
        ax[3, j].set_title("Hourly correlations • latest 510 days • red negative, blue positive")
        for a in ax[:3, j]:
            a.axhline(0, c="#162637", lw=0.8)
            a.grid(alpha=0.19)
    fig.savefig(OUT / "regimes.png", dpi=105)


if __name__ == "__main__":
    panels()
