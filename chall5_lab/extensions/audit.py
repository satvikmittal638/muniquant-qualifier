"""Independent checks of the submitted C5 tables. Game dates only."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from ..data import DAYS, load

OUT = Path(__file__).resolve().parent / "results"


def features(b, n, a):
    cols = ["MACR_aft-", "PHYS_pre-", "INVE_aft+", "TRAD_pre+"]
    flags = (a[cols] == 0).astype(int)
    score = flags @ np.array([1, 1, -1, -1])
    period = pd.DataFrame(
        dict(
            score=score,
            good=a.index.dayofweek != 3,
            ret=(b.close.values[11::12] / b.open.values[::12] - 1) * 10000,
            vol=b.volume_lots.values.reshape(-1, 12).mean(1),
            spread=b.avg_spread_usd.values.reshape(-1, 12).mean(1),
        ),
        index=a.index,
    )
    period["lagvol"] = period.vol.shift(1).rolling(5).mean()
    period["liquid"] = period.lagvol >= 18
    period["pair"] = a["INVE_aft+"].eq(1) & a["INVE_aft-"].eq(1)
    period["diff"] = (
        n[n.k.isin(["INVE_aft+", "INVE_aft-"])]
        .assign(signed=lambda t: t.strength * np.where(t.sentiment == "positive", 1, -1))
        .groupby("tradable_from_bar")
        .signed.sum()
        .rename(index=lambda t: t.normalize())
        .reindex(a.index, fill_value=0)
    )
    return period, flags


def nw(x, k=60):
    x = np.asarray(x)
    z = x - x.mean()
    s = z @ z + 2 * sum((1 - i / (k + 1)) * (z[i:] @ z[:-i]) for i in range(1, min(len(x), k + 1)))
    return x.sum() / np.sqrt(s) if s > 0 else np.nan


def main():
    b, n, _, a = load(DAYS)
    d, flags = features(b, n, a)
    h = (b.close / b.open - 1).values.reshape(-1, 12) * 10000
    complete = d[d.pair]
    print(
        "paired inventory",
        len(complete),
        complete["diff"].corr(complete.ret),
        complete["diff"].corr(pd.Series(h[:, 0], index=d.index)),
    )
    print("pair frequencies")
    for v in flags:
        x = a[v].eq(1)
        y = a[v[:-1] + ("-" if v.endswith("+") else "+")].eq(1)
        print(v, sum(x & y), round(x.mean() * y.sum(), 1), round(x.corr(y), 3))
    df = []
    for year in range(2021, 2027):
        idx = d.index.year == year
        r = h[idx]
        f = d.loc[idx]
        df.append(
            dict(
                year=year,
                vr=f.ret.var() / r.var(0, ddof=1).sum(),
                vr_log=np.log1p(r * 1e-4).sum(1).var() / np.log1p(r * 1e-4).var(0).sum(),
                n=len(f),
                thursday=f.ret[f.index.dayofweek == 3].std() / 100,
            )
        )
    years = pd.DataFrame(df)
    print(years.round(4))
    years.to_csv(OUT / "annual.csv", index=False)
    monthly = d.groupby(d.index.to_period("M"))[["vol", "spread"]].mean()
    monthly.to_csv(OUT / "months.csv")
    print(monthly[monthly.vol < 18].round(2))
    quarters = []
    for p, g in d[d.good & (d.index.year >= 2021)].groupby(lambda t: t.to_period("Q")):
        r, pval = pearsonr(g.score, g.ret)
        quarters.append(dict(quarter=str(p), days=len(g), corr=r, p=pval))
    q = pd.DataFrame(quarters)
    print(q.tail(8).round(3))
    q.to_csv(OUT / "quarters.csv", index=False)
    rows = []
    for start, end in [(2021, 2024), (2025, 2026), (2026, 2026)]:
        mask = (d.index.year >= start) & (d.index.year <= end)
        f = d.loc[mask]
        print(start, end, "std", f.ret.groupby(f.index.dayofweek).std().round(1).tolist())
        print(
            "flags bp", [(v, round(f.ret[flags[v] == 1].mean() - f.ret.mean(), 2)) for v in flags]
        )
        for sig in ["normal", "stress", "all"]:
            subset = mask & d.good
            if sig != "all":
                subset &= d.liquid.eq(sig == "normal")
            u = d[subset]
            active = u[u.score != 0]
            r, p = pearsonr(u.score, u.ret)
            sign = active.ret * np.sign(active.score)
            spread = h[subset & (d.score >= 1)].mean(0) - h[subset & (d.score <= -1)].mean(0)
            rows.append(
                dict(
                    years=f"{start}-{end}",
                    group=sig,
                    n=len(u),
                    active=len(active),
                    r=r,
                    p=p,
                    gross_bps=sign.mean(),
                    **{f"h{i + 8}": x for i, x in enumerate(spread)},
                )
            )
        print("weekday links")
        for i, col in enumerate(["PHYS_pre-", "MACR_aft-", "TRAD_pre+", None, "INVE_aft+"]):
            t = f[f.index.dayofweek == i]
            print(
                i, round(t.score.corr(t.ret), 3), round(flags[col].corr(t.ret), 3) if col else "-"
            )
    study = pd.DataFrame(rows)
    study.to_csv(OUT / "missing.csv", index=False)
    print(study.iloc[:, :9].round(3).to_string(index=False))
    pairs = []
    for year in [2025, 2026, 0]:
        y = h[d.index.year == year] if year else h[d.index.year >= 2025]
        for s, t in [(15, 16), (8, 10), (10, 19)]:
            x, v = y[:, s - 8], y[:, t - 8]
            for cutoff in [0, 20, 40, 60, 80]:
                decision = np.sign(x) * (abs(x) > cutoff)
                move = decision * v - 5 * abs(decision)
                active = move[decision != 0]
                pairs.append(
                    dict(
                        year=year,
                        source=s,
                        target=t,
                        cutoff=cutoff,
                        count=len(active),
                        r=pearsonr(x, v).statistic,
                        rank=spearmanr(x, v).statistic,
                        mean=active.mean(),
                        se=active.std(ddof=1) / np.sqrt(len(active)),
                        nw=nw(move, 5),
                    )
                )
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(OUT / "hour_pairs.csv", index=False)
    print(pairs[(pairs.year == 0) & (pairs.cutoff == 0)].round(3))


if __name__ == "__main__":
    main()
