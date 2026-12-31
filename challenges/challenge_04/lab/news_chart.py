"""Separate sign frequency from sign agreement and display sampling uncertainty."""

import numpy as np

from .links import links
from .plots import colors, plt
from .tapes import OUT, books


def main():
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), constrained_layout=True)
    for col, (name, args) in enumerate(books().items()):
        b, _, f, r = args
        opens = b.open.values[-6120::12]
        y = (b.close.values[-6120:].reshape(-1, 12) / opens[:, None] - 1) * 10000
        keys = (2 * f["INVE_pre-"].gt(0) + f["INVE_pre+"].gt(0)).values[-510:]
        a = axes[0, col]
        for k, label in enumerate(["Neither", "Positive only", "Negative only", "Both"]):
            m = y[keys == k]
            a.plot(
                np.arange(8, 20),
                m.mean(0),
                color=colors[k],
                lw=2,
                marker=".",
                label=f"{label} ({len(m)})",
            )
        a.legend(ncol=2, fontsize=8, loc="lower left")
        a.set_title(name + "   •   average move since open (bp)")
        a.set_xticks(range(8, 20))
        a.set_ylim(-57, 32)
        a.set_xlabel("Hour of game bar")
        ps = links(*args)
        a = axes[1, col]
        for j, (k, label) in enumerate(
            [
                ("GT", "geopolitics × trade"),
                ("ET", "energy × trade"),
                ("EG", "energy × geopolitics"),
            ]
        ):
            side = ps[k][-6120::12]
            active = side != 0
            z = (r.values[-510:] * side)[active]
            a.errorbar(
                z.mean(),
                j,
                xerr=1.96 * z.std(ddof=1) / np.sqrt(len(z)),
                fmt="o",
                color=colors[2],
                capsize=4,
            )
            a.text(-60, j + 0.22, f"{label}   •   {len(z)} days", va="center", fontsize=9)
        a.set_xlim(-63, 137)
        a.set_ylim(-0.45, 2.56)
        a.axvline(0, color="#172634", lw=0.8)
        a.set_yticks([])
        a.set_title("Signed daily move per active pair (bp)")
        a.set_xlabel("Mean and approximate 95% interval before selection adjustment", fontsize=9)
        axes[0, col].axhline(0, color="#172634", lw=0.8)
        for a in axes[:, col]:
            a.grid(alpha=0.2)
    fig.suptitle(
        "Morning inventory labels and news pairs   •   latest 510 days before costs", fontsize=15
    )
    fig.savefig(OUT / "news.png", dpi=107)


if __name__ == "__main__":
    main()
