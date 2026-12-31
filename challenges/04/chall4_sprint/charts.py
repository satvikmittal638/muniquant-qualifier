import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .study import OUT, books, paths, targets


def plot():
    fig, axes = plt.subplots(4, 2, figsize=(12, 11), constrained_layout=True)
    colors = ["#126c7d", "#b7541a", "#7951a0", "#397424"]
    for col, (name, args) in enumerate(books().items()):
        b, _n, f, _r = args
        tab = targets(args)
        day = f.index[-510:]
        keys = [
            "armed",
            "trim_gain_10h_50bp",
            "delay_weak_long_2h",
            "vol_limit_20_180",
            "add_dip_6h_50bp",
        ]
        labs = [
            "Original",
            "Trim winners after 10h",
            "Defer +1 by 2h",
            "Cap size in high vol",
            "Add to losses at 6h",
        ]
        q = np.stack([tab[k] for k in keys])
        z = paths(b, q)[:, 6:, :]
        zlag = paths(b, q, 5, 1)[:, 6:, :]
        for row, x in enumerate([z, zlag]):
            pnl = np.diff(np.cumprod(1 + x, axis=2), axis=2, prepend=1) * 1000
            ax = axes[row, col]
            for i in range(1, len(keys)):
                y = (pnl[i] - pnl[0]).reshape(510, 12).sum(1)
                ax.plot(day, y.cumsum(), label=labs[i], color=colors[i - 1], lw=1.5)
            ax.set_title(
                name
                + ("  •  base costs" if not row else "  •  5 bp and 1h delay")
                + "  •  added P&L ($k)"
            )
            ax.axhline(0, c="#252836", lw=0.7)
            ax.axvline(day[-170], ls="--", c="#252836")
            ax.axvline(day[-340], ls=":", c="#252836")
            ax.tick_params(axis="x", labelsize=8)
            if not row:
                ax.legend(ncols=2, fontsize=7)
        base = q[0, -6120::12]
        y = (b.close.values[-6120:].reshape(-1, 12) / b.open.values[-6120::12, None] - 1) * 1e4
        for row, seg in [(2, slice(0, -170)), (3, slice(-170, None))]:
            ax = axes[row, col]
            for i, k in enumerate([-2, -1, 1, 2]):
                v = y[seg][base[seg] == k] * np.sign(k)
                ax.plot(
                    np.arange(8, 20),
                    v.mean(0),
                    c=colors[i],
                    lw=2,
                    marker=".",
                    label=f"{k:+d} lots ({len(v)} days)",
                )
            ax.axhline(0, c="#252836", lw=0.7)
            ax.set_xticks(np.arange(8, 20))
            ax.set_title(
                ("Earlier 340" if row == 2 else "Latest 170")
                + "  •  mean signed move since 08:00 (bp)"
            )
            ax.legend(fontsize=7, ncols=2)
        for a in axes[:, col]:
            a.grid(alpha=0.17)
    fig.savefig(OUT / "timing.png", dpi=103)


if __name__ == "__main__":
    plot()
