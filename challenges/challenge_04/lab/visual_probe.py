import numpy as np
import pandas as pd

from .plots import colors, plt
from .tapes import OUT, books


def probe():
    fig, ax = plt.subplots(4, 2, figsize=(13, 11), constrained_layout=True)
    for j, (name, (b, _n, f, r)) in enumerate(books().items()):
        t = f.index
        ax[0, j].plot(t, b.open.iloc[::12], color=colors[2])
        ax[0, j].plot(t, b.open.iloc[::12].rolling(80).mean(), color=colors[0])
        ax[0, j].set_title(f"{name} prices • red = 80-day trailing average")
        ret = pd.DataFrame(
            np.log(b.close / b.open).to_numpy().reshape(-1, 12) * 10000,
            index=t,
            columns=np.arange(8, 20),
        )
        ma = np.log(b.open.iloc[::12].to_numpy() / b.open.iloc[::12].rolling(80).mean().to_numpy())
        m = f["INVE_pre-"].gt(0).astype(int)
        p = f["INVE_pre+"].gt(0).astype(int)
        for nm, k, c in [
            ("Pre−", 2 * m - 1, colors[2]),
            ("Both vs neither", m + p - 1, colors[3]),
            ("Positive AC", f["INVE_aft+"].gt(0), colors[1]),
            ("Fade vs SMA80", -np.sign(ma), colors[0]),
        ]:
            ax[1, j].plot(
                t,
                (r * k - 2.5 * abs(pd.Series(np.asarray(k, dtype=float), index=t).diff())).cumsum()
                / 100,
                label=nm,
                c=c,
            )
        ax[1, j].set_title("Cumulative daily payoffs in percentage points • one unit")
        ax[1, j].legend(ncol=2, fontsize=8)
        for a in ax[:2, j]:
            a.grid(alpha=0.2)
            a.axvline(t[-510], ls="--", lw=1, c="k")
        for row, (yy, title) in enumerate([(ret, "All days"), (ret.iloc[-510:], "Latest 510")], 2):
            v = yy.copy()
            groups = [
                (lab, v.loc[idx.reindex(v.index)].mean())
                for lab, idx in [
                    ("No stock pre", (p + m) == 0),
                    ("Both pre", (p + m) == 2),
                    ("Pre− only", (m - p) > 0),
                    ("Pre+ only", (p - m) > 0),
                    ("Evening stock +", f["INVE_aft+"] > 0),
                    ("Prior intra stock +", f["INVE_int+"].shift() > 0),
                    ("Prior intra energy −", f["ENER_int-"].shift() > 0),
                    ("Prior intra supply −", f["SUPP_int-"].shift() > 0),
                ]
            ]
            a = ax[row, j]
            values = np.stack([g[1].to_numpy() for g in groups])
            a.imshow(values, aspect="auto", vmin=-9, vmax=9, cmap="RdBu")
            a.set_yticks(range(len(groups)), [g[0] for g in groups], fontsize=8)
            a.set_xticks(range(12), ret.columns)
            for col in range(12):
                for row_id in range(len(groups)):
                    a.text(
                        col,
                        row_id,
                        f"{values[row_id, col]:.0f}",
                        ha="center",
                        va="center",
                        size=8,
                        color="white" if abs(values[row_id, col]) > 5 else "#233750",
                    )
            a.set_title(f"{title} • average return per bar (bp)")
    fig.savefig(OUT / "timing.png", dpi=100)


if __name__ == "__main__":
    probe()
