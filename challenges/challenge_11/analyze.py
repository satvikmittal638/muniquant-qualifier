"""Reproduce the historical signal comparison using only the challenge CSV files."""
import numpy as np
from backtest import history
from my_bot import BARS, on_headline


def analyze():
    bars, news = history()
    features = []
    daily = []
    up = []
    for i in range(0, len(bars), BARS):
        opening = bars[i]
        headlines = news[opening["timestamp"]]

        def contains(category, sentiment, window):
            return any(n["category"] == category and n["sentiment"] == sentiment and
                       n["window"] == window for n in headlines)

        thursday = opening["weekday"] == "Thu"
        missing = not contains("TRADE_POLICY", "positive", "after_close")
        macro = contains("MACRO", "negative", "pre_open")
        production = any(map(on_headline, headlines))
        features.append([1, thursday, thursday and missing, macro, production,
                         len(up) >= 2 and all(up[-2:])])
        day = bars[i:i+BARS]
        up.append(float(day[-1]["close"]) > float(opening["open"]))
        daily.append(sum(10000 * (float(row["close"]) / float(row["open"]) - 1) for row in day))

    names = ["Intercept", "Thursday", "Thursday missing policy", "Negative macro",
             "Strong positive production", "Two up days"]
    for label, period in [("Early", slice(0, 1045)), ("Recent", slice(1045, None)),
                          ("Final 170", slice(1396, None))]:
        x = np.asarray(features, dtype=float)[period]
        y = np.asarray(daily)[period]
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        print(f"\n{label} ({len(y)} days), daily sum of hourly returns in basis points")
        for name, value in zip(names, beta):
            print(f"{name:30} {value:+7.2f}")
        for condition, name in [(x[:, 4] == 1, "Production trigger"),
                                (x[:, 4] == 0, "No production trigger"),
                                (x[:, 2] == 1, "Thursday without policy"),
                                (x[:, 1] > x[:, 2], "Thursday with policy")]:
            print(f"{name:30} {y[condition].mean():+7.2f} mean over {condition.sum()} days")


if __name__ == "__main__":
    analyze()
