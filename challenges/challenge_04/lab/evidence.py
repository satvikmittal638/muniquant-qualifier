"""Paired block inference, spread sensitivity, and full path diagnostics."""

import numpy as np
import pandas as pd

from .links import links
from .plots import colors, plt
from .policy import RULE
from .search import paths, sr
from .tapes import OUT, books


def bootstrap(x, days):
    # Same sampled blocks for both paths, preserving hours of inactivity.
    z = x.reshape(2, -1, 12 * days)
    n = z.shape[1]
    counts = np.random.default_rng(1747).multinomial(n, np.ones(n) / n, size=10000)
    mu = counts @ z.sum(2).T / (n * 12 * days)
    m2 = counts @ (z * z).sum(2).T / (n * 12 * days)
    sample = mu * np.sqrt(3024 * (1 - 1 / (n * 12 * days)) / (m2 - mu * mu))
    return np.quantile(sample[:, 1] - sample[:, 0], [0.025, 0.975])


def expand(ps, b):
    # Compare with a mechanical choice made at each boundary using only earlier windows.
    keys = ["v1", "veto", "strong", "v1.GT.1", "strong.GT.1", "strong.ES.1", RULE, "strong.all5.1"]
    q = np.stack([ps[k] for k in keys])
    base = paths(b, q)
    stress = paths(b, q, 5, 1)
    selected = []
    for i in range(6, 9):
        u = sr(base[:, i - 2 : i].reshape(len(q), -1))
        v = sr(stress[:, i - 2 : i].reshape(len(q), -1))
        selected.append(keys[np.argmax(u + v)])
    z = ps["v1"].copy()
    for i, k in enumerate(selected):
        start = 432 + (i + 6) * 2040
        z[start : start + 2040] = ps[k][start : start + 2040]
    return selected, z


def main():
    rows = []
    intervals = []
    folds = []
    fig, ax = plt.subplots(3, 2, figsize=(12, 9), constrained_layout=True)
    for col, (name, args) in enumerate(books().items()):
        b, _n, f, _r = args
        ps = links(*args)
        selected, ps["rolling"] = expand(ps, b)
        print(name, selected)
        keys = ["v1", RULE, "strong", "strong.GT.1", "strong.ES.1", "strong.all5.1", "rolling"]
        q = np.stack([ps[k] for k in keys])
        op = b.open.values[432:].reshape(9, 2040)
        half = b.avg_spread_usd.values[432:].reshape(9, 2040) / 2
        for case, fee, delay in [
            ("base", 2.5, 0),
            ("lag", 2.5, 1),
            ("stress", 5, 1),
            ("half_spread", half / op * 1e4, 0),
            ("spread_plus_tick", (half + 0.5) / op * 1e4, 0),
            ("two_late", 5, 2),
        ]:
            x = paths(b, q, fee, delay)
            z = q[:, 432:].reshape(len(q), 9, 2040).copy()
            z[:, :, 0] = 0
            if delay:
                z[:, :, delay:] = z[:, :, :-delay].copy()
                z[:, :, :delay] = 0
            for period, start in [("all", 0), ("recent", 6), ("last", 8)]:
                y = x[:, start:]
                if period != "all":
                    for d in [5, 10]:
                        lo, hi = bootstrap(y[:2], d)
                        intervals.append(
                            dict(tape=name, case=case, period=period, days=d, low=lo, high=hi)
                        )
                for i, key in enumerate(keys):
                    if key == "rolling" and start == 0:
                        continue
                    eq = 1e6 * np.cumprod(1 + y[i], axis=-1)
                    draw = 1 - eq / np.maximum(np.maximum.accumulate(eq, axis=-1), 1e6)
                    pos = z[i, start:]
                    closes = (pos != 0) & (pos * np.roll(pos, -1, axis=1) <= 0)
                    counts = closes.sum(1)
                    rows.append(
                        dict(
                            tape=name,
                            case=case,
                            period=period,
                            rule=key,
                            sharpe=sr(y[i].ravel()),
                            net=(eq[:, -1] - 1e6).sum(),
                            worst_dd=draw.max(),
                            trades=counts.sum(),
                            min_trades=counts.min(),
                            wins=(eq[:, -1] > 1e6).sum(),
                        )
                    )
                    if period == "all" and case == "base":
                        for j in range(9):
                            pnl = np.diff(np.r_[1e6, eq[j]]).reshape(-1, 12).sum(1)
                            folds.append(
                                dict(
                                    tape=name,
                                    rule=key,
                                    fold=j + 1,
                                    start=f.index[36 + j * 170],
                                    sharpe=sr(y[i, j]),
                                    trades=counts[j],
                                    net=pnl.sum(),
                                    without_best5=np.sort(pnl)[:-5].sum(),
                                    dd=draw[j].max(),
                                )
                            )
            if case == "base":
                for i, legend in enumerate(["Original", "Three links"]):
                    c = colors[2 + i]
                    daily = (1e6 * np.cumprod(1 + x[i, 6:], axis=1)[:, 11::12] - 1e6) / 1000
                    adjusted = daily + np.r_[0, daily[:-1, -1].cumsum()][:, None]
                    ax[0, col].plot(f.index[-510:], adjusted.ravel(), label=legend, c=c, lw=1.6)
                    ax[1, col].bar(
                        np.arange(9) + 1 + (i - 0.5) * 0.38, sr(x[i]), width=0.37, color=c
                    )
                ax[0, col].set_title(name + "   •   510-day P&L ($ thousands)")
                ax[0, col].legend(fontsize=9)
                ax[0, col].tick_params(axis="x", rotation=25)
                for k in [-340, -170]:
                    ax[0, col].axvline(f.index[k], ls=":", color="k")
                ax[1, col].set_title("Hourly Sharpe in each 170-day replay")
                ax[1, col].set_xticks(range(1, 10))
                ax[1, col].axvspan(6.5, 9.5, color="#008874", alpha=0.08)
        data = pd.DataFrame(rows)
        df = data[(data.tape == name) & (data.period == "recent")].pivot(
            index="case", columns="rule", values="sharpe"
        )
        df = df.loc[["base", "half_spread", "spread_plus_tick", "lag", "stress", "two_late"]]
        for i, k in enumerate(keys[:2]):
            bars = ax[2, col].barh(
                np.arange(6) + (i - 0.5) * 0.39, df[k], height=0.38, color=colors[i + 2]
            )
            ax[2, col].bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
        ax[2, col].set_yticks(
            np.arange(6),
            [
                "2.5 bp",
                "Half spread",
                "Half + tick",
                "2.5 bp, 1h lag",
                "5 bp, 1h lag",
                "5 bp, 2h lag",
            ],
        )
        ax[2, col].invert_yaxis()
        ax[2, col].set_xlim(0, df[keys[:2]].max().max() * 1.18)
        ax[2, col].set_title("Hourly Sharpe over the last 510 days")
        for a in ax[:, col]:
            a.grid(alpha=0.2)
            a.set_axisbelow(True)
    fig.savefig(OUT / "comparison.png", dpi=108)
    data.to_csv(OUT / "evidence.csv", index=False)
    pd.DataFrame(intervals).to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT / "folds.csv", index=False)


if __name__ == "__main__":
    main()
