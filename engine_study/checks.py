"""Check the replication against both recorded sessions and simple alternatives."""

import numpy as np
import pandas as pd
from scipy.stats import poisson

from .data import OUT, returns
from .headlines import fit, mass


def test_replica(data):
    rows = []
    for label, sets in data.items():
        _, news, counts = sets[0]
        model, _, alpha = fit(news, counts)
        common = model.extra_probability.values > 0.4
        p = np.where(common, np.where(model.extra_probability.values > 0.7, 0.8, 0.6), 0)
        rates = np.where(counts.columns.str.contains("_int"), 0.2, 1 / 15)
        for i, (b, n, f) in enumerate(sets):
            y = f.iloc[1 - i :].values
            intra = n.loc[n.window == "intraday"]
            freq = intra.groupby("tradable_from_bar").size().reindex(b.index, fill_value=0)
            move = pd.Series(np.abs(returns(b).ravel()), index=b.index)
            move = move[move.index.hour != 8]
            norm = move / move.groupby(move.index.hour).transform("mean")
            rows.append(
                dict(
                    market=label,
                    source=["history", "live"][i],
                    days=len(y),
                    extra_slots=common.sum(),
                    estimated_alpha=alpha,
                    news_per_day=y.sum(axis=1).mean(),
                    nominal_mean=(rates + p).sum(),
                    nominal_sd=np.sqrt((rates + p * (1 - p)).sum()),
                    nominal_ll=np.log(mass(y, rates, p)).sum(),
                    poisson_ll=poisson.logpmf(y, model["mean"].values).sum(),
                    fitted_ll=np.log(
                        mass(y, model.poisson.values, model.extra_probability.values)
                    ).sum(),
                    intraday_size_corr=norm.corr(freq.loc[move.index]),
                    unique_templates=n.headline.nunique(),
                    minute_zero=(n.timestamp.dt.minute == 0).sum(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replication.csv", index=False)


def check_output():
    prices = pd.read_csv(OUT / "example_prices.csv", parse_dates=["timestamp"])
    news = pd.read_csv(OUT / "example_news.csv", parse_dates=["timestamp", "tradable_from_bar"])
    assert len(prices) == 2040 and prices.timestamp.is_unique
    assert (prices.open.values[1:] == prices.close.values[:-1]).all()
    assert (prices.close > 0).all() and news.news_id.is_unique
    assert news.tradable_from_bar.isin(prices.timestamp).all()
    assert (news.timestamp < news.tradable_from_bar).all()
    assert (
        news[news.window == "intraday"].timestamp.dt.ceil("h")
        == news[news.window == "intraday"].tradable_from_bar
    ).all()
    assert news.loc[news.window != "intraday", "tradable_from_bar"].dt.hour.eq(8).all()
