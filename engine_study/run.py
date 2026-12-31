"""Run from the workspace with python -m engine_study.run. No broker access."""

import argparse

import numpy as np
import pandas as pd

from . import boundary, checks, headlines, prices
from .data import OUT, ROOT, keys, load, returns


def boundary_items(label, first):
    path = ROOT / "practice_chall" / ("muniquant_qualifier_history " + label[1:]) / "news.csv"
    raw = pd.read_csv(path, parse_dates=["timestamp", "tradable_from_bar"])
    return raw[raw.tradable_from_bar == first].copy()


def example(training, seed, news_effect):
    b, news, counts = training
    dates = pd.bdate_range(b.index[-1].normalize() + pd.offsets.BDay(1), periods=170)
    synthetic, labels = headlines.generate(news, counts, dates, seed)
    first = dates[0] + pd.Timedelta(hours=8)
    known = boundary_items("C4", first)
    synthetic = synthetic.loc[
        ~((synthetic.tradable_from_bar == first) & (synthetic.window == "after_close"))
    ]
    synthetic = pd.concat([known, synthetic], ignore_index=True)
    labels.iloc[0] = (
        keys(synthetic[synthetic.tradable_from_bar.dt.normalize() == dates[0]])
        .value_counts()
        .reindex(labels.columns, fill_value=0)
    )
    assert len(synthetic) == labels.values.sum()
    rng = np.random.default_rng(seed + 1)
    x = prices.simulate(training, dates, labels, rng, use_news=news_effect)[0]
    # Unknown final sub-tick price. Never use a live estimate in the generated example.
    initial = b.close.iat[-1] + rng.uniform(-0.25, 0.25)
    close = np.round(initial * np.exp(x.ravel().cumsum() * 1e-4), 2)
    stamp = dates.repeat(12) + pd.to_timedelta(np.tile(np.arange(8, 20), len(dates)), unit="h")
    pd.DataFrame(
        dict(timestamp=stamp, open=np.r_[round(initial, 2), close[:-1]], close=close)
    ).to_csv(OUT / "example_prices.csv", index=False, date_format="%Y-%m-%d %H:%M")
    synthetic.to_csv(OUT / "example_news.csv", index=False, date_format="%Y-%m-%d %H:%M")
    checks.check_output()


def diagnostics(data):
    rows = []
    for market in ["C3", "C4"]:
        (b, _hist, _counts), (lb, news, _live) = data[market]
        known = boundary_items(market, lb.index[0])
        match = len(
            known.merge(
                news, on=["timestamp", "category", "strength", "sentiment", "tradable_from_bar"]
            )
        )
        assert len(known) == match
        rms2 = pd.Series((np.vstack([returns(b), returns(lb)]) ** 2).mean(1))
        metrics = dict(
            market=market,
            carryover=match,
            opening_items=(news.tradable_from_bar == lb.index[0]).sum(),
            grid_history=(b.close.mod(0.5) == 0).mean(),
            live_cent_values=len(np.unique(np.rint(lb.close * 100) % 100)),
            live_items=len(news),
            live_templates=news.headline.nunique(),
        )
        for length in [1, 3, 5, 10, 20, 40]:
            err = np.sqrt(rms2) - np.sqrt(rms2.shift().rolling(length).mean())
            metrics[f"rmse_{length}d"] = np.sqrt(np.mean(err.iloc[-170:] ** 2))
        rows.append(metrics)
    pd.DataFrame(rows).to_csv(OUT / "sanity.csv", index=False)


def chart(data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
    fig.suptitle(
        "Challenge 4   /   which parts of the live market carried over?",
        fontsize=17,
        fontweight="bold",
    )
    (b, _hist, ft), (live, _news, tab) = data["C4"]
    navy, green, orange, gray = "#234978", "#00806e", "#bb4d28", "#a9b5c4"
    v = pd.read_csv(OUT / "C4_volatility.csv")
    h = pd.read_csv(OUT / "C4_hours.csv")
    a = ax[0, 0]
    a.plot(range(1, 171), live.close.values[11::12], color=navy, lw=1.7)
    a.axhline(b.close.iat[-1], ls="--", lw=1, color=gray)
    a.set_title("Recorded daily close  •  USD per tonne")
    a.set_xlabel("Live game day")
    a = ax[0, 1]
    a.plot(range(1, 171), v.actual_rms, color=gray, lw=1.35, label="Realized")
    a.plot(range(1, 171), v.predicted_rms, color=green, lw=2, label="Forecast before day opens")
    a.axhline(v.constant.iat[0], ls=":", c=navy, label="Historical constant")
    a.set_title("Daily RMS of hourly returns  •  basis points")
    a.set_xlabel("Live game day")
    a.legend(fontsize=8)
    a = ax[1, 0]
    for x, c, k in [(h.historical_sd, navy, "Prior 510 days"), (h.live_sd, green, "Live 170 days")]:
        a.plot(h.hour, x, marker="o", c=c, label=k)
    a.set_xticks(h.hour)
    a.set_ylim(0, 55)
    a.set_title("Hourly return volatility  •  basis points")
    a.set_xlabel("Game hour")
    a.legend(fontsize=8)
    a = ax[1, 1]
    group = (
        pd.read_csv(OUT / "news_parameters.csv")
        .query("market=='C4'")
        .sort_values("expected_presence")
    )
    x = np.arange(len(group))
    a.scatter(x, 100 * group.observed_presence, color=green, s=14, label="Live")
    a.plot(x, 100 * group.expected_presence, color=navy, lw=1.75, label="History model")
    a.set_title("Days with each headline type  •  percent")
    a.set_xlabel("54 combinations sorted by predicted frequency")
    a.legend(fontsize=8)
    a = ax[2, 0]
    for lbl, df, c in [
        ("Practice", data["Practice"][0], gray),
        ("Challenge 4", data["C4"][0], navy),
        ("Live", data["C4"][1], orange),
    ]:
        bars, _, f = df
        s = np.select(
            [f.index.dayofweek == 3, f.index.dayofweek == 4],
            [1 - 2 * f["SUPP_aft+"].gt(0), 2 * f["ENER_pre+"].gt(0) - 1],
            default=0,
        )
        t = pd.Series(returns(bars).sum(1) * s, index=f.index).loc[s != 0]
        a.plot(t.rolling(40).mean(), color=c, label=lbl, lw=1.45)
    a.axhline(0, color="black", lw=0.7)
    a.set_title("Old weekday rule  •  last 40 active days, mean bp")
    a.legend(fontsize=8)
    a = ax[2, 1]
    for width, col, label in [(0.38, navy, "Historical"), (0.38, orange, "Live")]:
        z = ft.iloc[-510:] if label == "Historical" else tab
        bars = b.iloc[-6120:] if label == "Historical" else live
        y = returns(bars).sum(1)
        groups = 2 * z["INVE_pre-"].gt(0).values + z["INVE_pre+"].gt(0).values
        bins = [y[groups == j] for j in range(4)]
        a.bar(
            np.arange(4) + (-0.19 if label == "Historical" else 0.19),
            [x.mean() for x in bins],
            width,
            yerr=[x.std(ddof=1) / np.sqrt(len(x)) for x in bins],
            capsize=3,
            color=col,
            label=label,
        )
    a.axhline(0, color="black", lw=0.7)
    a.set_xticks(range(4), ["Neither", "Positive only", "Negative only", "Both"])
    a.set_title("Morning inventory labels  •  daily log return, bp ±1 SE")
    a.legend(fontsize=8)
    for a in ax.ravel():
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.2)
        a.set_axisbelow(True)
    fig.savefig(OUT / "engine.png", dpi=100)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=973)
    p.add_argument("--inventory", action="store_true")
    p.add_argument("--generate-only", action="store_true")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.generate_only:
        from chall4_lab.tapes import view

        bars, news, counts, _ = view(ROOT / "practice_chall/muniquant_qualifier_history 4")
        example((bars, news, counts), args.seed, args.inventory)
        return
    data = load()
    example(data["C4"][0], args.seed, args.inventory)
    checks.test_replica(data)
    diagnostics(data)
    boundary.tests(data)
    headlines.evaluate(data)
    prices.compare(data)
    prices.directional(data)
    prices.simulate_test(data)
    chart(data)


if __name__ == "__main__":
    main()
