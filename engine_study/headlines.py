"""A distributional replica of arrival times, labels and strengths, fitted to history."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import beta, chisquare, kstest, poisson

from .data import OUT


def fit(news, counts):
    # First day lacks yesterday's after-close items.
    x = counts.iloc[1:]
    means = x.mean()
    window = means.index.str[5:8]
    common = means > 0.4
    rates = means[~common].groupby(window[~common]).mean()
    background = rates.loc[window].to_numpy()
    excess = (means - background).where(common, 0)
    groups = excess.groupby(means.index.str[:4]).transform(lambda z: z[z > 0].mean()).fillna(0)
    p = np.where(common, groups, 0)
    intraday = (
        news.loc[news.window == "intraday", "timestamp"]
        .dt.hour.value_counts(normalize=True)
        .sort_index()
    )
    alpha = minimize_scalar(
        lambda a: -beta.logpdf(news.strength, a, a).sum(), bounds=(1, 5), method="bounded"
    ).x
    return (
        pd.DataFrame(
            {"poisson": background, "extra_probability": p, "mean": means, "variance": x.var()}
        ),
        intraday,
        alpha,
    )


def mass(k, lam, p):
    return (1 - p) * poisson.pmf(k, lam) + p * poisson.pmf(k - 1, lam)


def evaluate(data):
    rows = []
    metrics = []
    for label, sets in data.items():
        _, news, ct = sets[0]
        fit_table, clock, alpha = fit(news, ct)
        fit_table["market"] = label
        lam = fit_table.poisson.to_numpy()
        p = fit_table.extra_probability.to_numpy()
        fit_table["expected_variance"] = lam + p * (1 - p)
        fit_table["expected_presence"] = 1 - (1 - p) * np.exp(-lam)
        if len(sets) == 2:
            _, live, counts = sets[1]
            y = counts.values
            fit_table["observed_presence"] = (counts > 0).mean()
            fit_table["live_mean"] = counts.mean()
            fit_table["live_variance"] = counts.var()
            ll = np.log(mass(y, lam, p)).sum(axis=1)
            simple = poisson.logpmf(y, fit_table["mean"].values).sum(axis=1)
            hour = (
                live.loc[live.window == "intraday", "timestamp"]
                .dt.hour.value_counts()
                .reindex(clock.index, fill_value=0)
            )
            sig = live.strength
            metrics.append(
                dict(
                    market=label,
                    extras=sum(p > 0),
                    strength_shape=alpha,
                    arrival_p=chisquare(hour, clock * hour.sum()).pvalue,
                    strength_ks=kstest(sig, "beta", args=(alpha, alpha)).statistic,
                    background_per_day=lam.sum(),
                    extra_per_day=p.sum(),
                    predicted_mean=(lam + p).sum(),
                    actual_mean=y.sum(axis=1).mean(),
                    predicted_sd=np.sqrt((lam + p * (1 - p)).sum()),
                    actual_sd=y.sum(axis=1).std(ddof=1),
                    poisson_loglik=simple.sum(),
                    mixture_loglik=ll.sum(),
                    days_improved=(ll > simple).sum(),
                    presence_mae=(fit_table.expected_presence - fit_table.observed_presence)
                    .abs()
                    .mean(),
                )
            )
        rows.append(fit_table)
    pd.concat(rows).to_csv(OUT / "news_parameters.csv")
    pd.DataFrame(metrics).to_csv(OUT / "news_validation.csv", index=False)
    print(pd.DataFrame(metrics).round(4).T)


def generate(news, counts, dates, seed):
    params, clock, alpha = fit(news, counts)
    rng = np.random.default_rng(seed)
    lam = params.poisson.values
    p = params.extra_probability.values
    dims = (len(dates), len(params))
    draws = rng.poisson(lam, dims) + rng.binomial(1, p, dims)
    cats = {c[:4]: c for c in news.category.unique()}
    templates = news.groupby(["category", "sentiment"]).headline.first()
    rows = []
    for i, day in enumerate(dates):
        for k, num in zip(params.index, draws[i], strict=True):
            cat = cats[k[:4]]
            sent = "positive" if k[-1] == "+" else "negative"
            w = {"aft": "after_close", "pre": "pre_open", "int": "intraday"}[k[5:8]]
            for _ in range(num):
                if w == "intraday":
                    hour = int(rng.choice(clock.index, p=clock.values))
                    when = day + pd.Timedelta(hours=hour)
                    eligible = when + pd.Timedelta(hours=1)
                else:
                    eligible = day + pd.Timedelta(hours=8)
                    when = (
                        (day - pd.offsets.BDay(1) + pd.Timedelta(hours=int(rng.integers(20, 24))))
                        if w == "after_close"
                        else day + pd.Timedelta(hours=int(rng.integers(5, 8)))
                    )
                when += pd.Timedelta(minutes=int(rng.integers(1, 60)))
                rows.append(
                    (
                        when,
                        when.strftime("%a"),
                        w,
                        cat,
                        sent,
                        round(rng.beta(alpha, alpha), 3),
                        templates[cat, sent],
                        eligible,
                    )
                )
    output = pd.DataFrame(
        rows,
        columns=[
            "timestamp",
            "weekday",
            "window",
            "category",
            "sentiment",
            "strength",
            "headline",
            "tradable_from_bar",
        ],
    ).sort_values("timestamp")
    output.insert(0, "news_id", [f"SIM-{i:06d}" for i in range(len(output))])
    return output, pd.DataFrame(draws, index=dates, columns=counts.columns)
