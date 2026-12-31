from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "practice_chall" / "muniquant_qualifier_history 5"
OUT = HERE / "results"
SPLIT = 1396
DAYS = 1566


def load(end=SPLIT):
    b = pd.read_csv(
        SRC / "prices_hourly.csv",
        index_col="timestamp",
        parse_dates=["timestamp", "bar_end"],
        nrows=end * 12,
    )
    n = pd.read_csv(SRC / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
    n = n[n.tradable_from_bar.isin(b.index)].copy()
    assert len(b) == end * 12 and b.index.is_unique and b.index.is_monotonic_increasing
    assert np.all(b.open.values[1:] == b.close.values[:-1])
    assert np.all(n.timestamp < n.tradable_from_bar) and n.news_id.is_unique

    def f(v):
        return v.values.reshape(-1, 12)

    y = f(1e4 * np.log(b.close / b.open))
    d = b.index[::12].normalize()
    n["k"] = (
        n.category.str[:4] + "_" + n.window.str[:3] + np.where(n.sentiment == "positive", "+", "-")
    )
    a = (
        n.groupby([n.tradable_from_bar.dt.normalize(), "k"])
        .size()
        .unstack(fill_value=0)
        .reindex(d, fill_value=0)
    )
    return b, n, y, a
