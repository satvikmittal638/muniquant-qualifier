from .data import OUT, np, pd
from .probe import markets


def study():
    rows = []
    for k, b, n, y, a, i in markets():
        n = n.copy()
        n["sg"] = np.where(n.sentiment == "positive", 1, -1)
        n["wt"] = n.strength * n.sg
        n["key"] = n.category.str[:4]
        pd.Series(y.sum(1), index=a.index)
        for when in ["open", "pre_open", "after_close", "intraday"]:
            s = n[n.window.ne("intraday") if when == "open" else n.window.eq(when)]
            for typ in ["sg", "wt", "count"]:
                g = s.groupby(["tradable_from_bar", "key"])
                votes = (
                    (g[typ].sum() if typ != "count" else g.size())
                    .unstack(fill_value=0)
                    .reindex(b.index, fill_value=0)
                )
                for h in [1, 4, 12] if when == "intraday" else [12]:
                    nxt = (
                        pd.Series(y.ravel(), index=b.index)[::-1]
                        .rolling(h, min_periods=1)
                        .sum()[::-1]
                    )
                    if when == "intraday":
                        nxt = nxt.where(nxt.index.hour > 8)
                        if h == 12:
                            nxt = pd.Series(
                                np.flip(np.cumsum(y[:, ::-1], axis=1), axis=1).ravel(),
                                index=b.index,
                            )
                    for name, sig in votes.items():
                        z = sig if typ != "sg" else np.sign(sig)
                        pnl = (z * nxt).fillna(0).values.reshape(-1, 12).sum(1)

                        def stat(v):
                            return round(v.sum() / np.sqrt(v @ v + 1e-9), 2)

                        rows.append(
                            dict(
                                market=k,
                                when=when,
                                topic=name,
                                type=typ,
                                hours=h,
                                early=stat(pnl[:i]),
                                late=stat(pnl[i:]),
                                a=stat(pnl[i : i + (len(pnl) - i) // 2]),
                                b=stat(pnl[i + (len(pnl) - i) // 2 :]),
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "effects.csv", index=False)
    print(
        df[(df.when == "open") & (df.type == "sg")].pivot(
            index="topic", columns="market", values="late"
        )
    )
    print(
        df[(df.market == 5) & (df.type == "sg")]
        .sort_values("late", key=abs, ascending=False)
        .head(16)
        .to_string(index=False)
    )
    print(df[(df.market == 5) & (df.when == "open")].to_string(index=False))


if __name__ == "__main__":
    study()
