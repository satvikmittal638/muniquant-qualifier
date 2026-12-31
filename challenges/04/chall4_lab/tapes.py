import numpy as np
import pandas as pd

from chall4_bot.research import P

OUT = P.parents[1] / "chall4_lab/results"


def view(f):
    b = pd.read_csv(
        f / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"], index_col="timestamp"
    )
    n = pd.read_csv(f / "news.csv", parse_dates=["tradable_from_bar", "timestamp"])
    n = n[n.tradable_from_bar.isin(b.index)].copy()
    n["s"] = np.where(n.sentiment == "positive", 1, -1)
    n["w"] = n.window.str[:3]
    n["cat"] = n.category.str[:4]
    n["k"] = n.cat + "_" + n.w + np.where(n.s > 0, "+", "-")
    n["day"] = n.tradable_from_bar.dt.normalize()
    f = n.pivot_table(index="day", columns="k", values="news_id", aggfunc="size", fill_value=0)
    f = f.reindex(b.index[::12].normalize(), fill_value=0)
    r = pd.Series((b.close.values[11::12] / b.open.values[::12] - 1) * 1e4, index=f.index)
    return b, n.drop(columns=["s", "w", "cat", "k", "day"]), f, r


folders = [P.parent / "muniquant_qualifier_history", P]


def books():
    return {k: view(folders[i]) for k, i in [("Practice", 0), ("Challenge 4", 1)]}
