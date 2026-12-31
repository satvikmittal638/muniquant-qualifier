"""Match reported sizing and compare with session resets and paced clips."""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from .audit import OUT, nw
from .paths import dynamic, fade, fast, inputs, metrics, paths, pulse


def main():
    x = inputs()
    end = len(x.price)
    st = x.start
    masks = {
        "full": slice(None),
        "early": slice(0, st),
        "recent": slice(st, None),
        "2025": x.b.index.year == 2025,
        "2026": x.b.index.year == 2026,
    }
    rows = []
    for name, q in paths(x, 0, end, True).items():
        if name in ("inventory_mom", "inventory"):
            continue
        for pace in (False, True):
            result, bound = dynamic(x, 0, q, 0.5 if name in ("blend", "blend_liq") else 1.0, pace)
            for k, mask in masks.items():
                v = [z[mask] for z in result]
                rec = metrics(*v)
                rec["return_pct"] = 100 * ((1 + v[0]).prod() - 1)
                rows.append(
                    dict(
                        name=name,
                        period=k,
                        paced=pace,
                        constrained_bars_full=bound,
                        nw=nw(v[0]),
                        **rec,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "capital.csv", index=False)
    print(
        df[(df.period == "recent") & (~df.paced)][["name", "sharpe", "nw", "trades", "return_pct"]]
        .round(3)
        .to_string(index=False)
    )
    grid = []
    for lb in [36, 48, 60, 72, 96]:
        for hold in [24, 36, 48, 60, 72]:
            for cut in [0.04, 0.05, 0.06]:
                sig = pulse(x, lb, cut)
                q = fade(sig, st, end, hold)
                app = metrics(*fast(x, st, q))
                grid.append(dict(lb=lb, hold=hold, cut=cut, **app))
    grid = pd.DataFrame(grid)
    print(grid[grid.cut == 0.05].pivot(index="lb", columns="hold", values="sharpe").round(2))
    grid.to_csv(OUT / "fade_grid.csv", index=False)
    # 60h spacing of forecast origins removes overlapping targets but reuses prices in predictors.
    rows = []
    for lb in [60, 72]:
        for spacing in [60, 60 + lb]:
            for phase in range(spacing):
                i = np.arange(st + phase, end - 60 + 1, spacing)
                past = x.price[i] / x.price[i - lb] - 1
                future = x.b.close.to_numpy()[i + 59] / x.price[i] - 1
                r, p = pearsonr(past, future)
                rows.append(
                    dict(look=lb, stride=spacing, phase=phase, n=len(i), r=r, uncorrected_p=p)
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "origins.csv", index=False)
    print(
        df.groupby(["look", "stride"])
        .r.agg(["min", "median", "max", lambda r: (r < 0).mean()])
        .round(3)
    )
    # Signed portfolio correlations on a fresh start.
    p = paths(x, st, end)
    rs = pd.DataFrame({k: fast(x, st, q)[0] for k, q in p.items()})
    rs.corr().to_csv(OUT / "correlations.csv")
    print(rs.corr()["mom"].round(3))
    legs = []
    for name in ["mom", "mh", "liquid", "strict"]:
        q = p[name]
        starts = np.where((q != 0) & (q * np.r_[0, q[:-1]] <= 0))[0]
        stops = np.where((q != 0) & (q * np.r_[q[1:], 0] <= 0))[0]
        for lo, hi in zip(starts, stops, strict=True):
            entry = x.price[st + lo]
            exit = x.b.close.iat[st + hi]
            gross = q[lo] * (exit / entry - 1)
            legs.append(
                dict(
                    name=name,
                    entry=x.b.index[st + lo],
                    last=x.b.index[st + hi],
                    pos=q[lo],
                    length=hi - lo + 1,
                    gross=gross,
                    net=gross - 0.00025 * (1 + (exit / entry if hi + 1 < len(q) else 0)),
                )
            )
    legs = pd.DataFrame(legs)
    legs.to_csv(OUT / "legs.csv", index=False)
    print(
        legs.groupby(["name", "pos"]).net.agg(["size", "mean", lambda v: (v > 0).mean()]).round(4)
    )


if __name__ == "__main__":
    main()
