"""Threats to the paired bootstrap. Modify news at story level and add price innovations."""

import numpy as np
import pandas as pd

from ..extensions.paths import inputs
from .monte import build, draw, metric, plans
from .prelaunch import OUT


def encode(x):
    n = x.n.sort_values("tradable_from_bar")
    ids = x.b.index.get_indexer(n.tradable_from_bar)
    counts = np.bincount(ids, minlength=len(x.b))
    topics = ["INVENTORIES", "MACRO", "PHYSICAL_DEMAND", "TRADE_POLICY"]
    # The four opening flags are after-close inventory (+), macro (-),
    # pre-open physical demand (-), trade policy (+), respectively.
    category = pd.Categorical(
        n.category, categories=topics + sorted(set(n.category) - set(topics))
    ).codes
    window = n.window.map({"after_close": 1, "pre_open": 2, "intraday": 3}).to_numpy()
    signal = np.where(n.sentiment == "positive", 1, -1) * (1000 * n.strength).round().to_numpy(int)
    return counts, counts.cumsum() - counts, category, window, signal


def generate(data, idx, rng, level):
    counts, offset, topic, window, weight = data
    nums = counts[idx.ravel()]
    bar = np.repeat(np.arange(idx.size), nums)
    item = offset[idx.ravel()[bar]] + np.arange(bar.size) - np.repeat(nums.cumsum() - nums, nums)
    cat = topic[item]
    win = window[item]
    amt = weight[item]
    if level:
        # Replace signed strengths using the same category and session window.
        # A sign change also changes the applicable headline text template.
        good = rng.random(len(item)) < level
        # Resample sign and strength within matching topic/window strata below.
        # These alternate events keep the original batch calendar and story count.
        for key in np.unique(10 * cat + win):
            mask = (10 * cat + win == key) & good
            pool = weight[offset[1056 * 12] :][(10 * topic + window)[offset[1056 * 12] :] == key]
            if mask.any() and len(pool):
                amt[mask] = rng.choice(pool, mask.sum())

    def agg(w):
        return np.bincount(bar, weights=w, minlength=idx.size).reshape(idx.shape).astype(int)

    h = agg(amt)
    inv = agg(amt * (cat == 0)) - 400
    inv = np.where((idx % 12 == 0) & (abs(inv) >= 1000), np.sign(inv), 0)
    missing = np.zeros((len(idx), 170), int)
    for k, sgn in enumerate([1, -1, -1, 1]):
        flag = (cat == k) & (win == 1 + k // 2) & (amt * sgn > 0)
        missing -= sgn * (agg(flag)[:, ::12] == 0)
    return h, inv, np.sign(missing) * (idx[:, ::12] // 12 % 5 != (1056 + 3) % 5)


def main():
    x = inputs()
    rng = np.random.default_rng(7502)
    feed = build(x)
    data = encode(x)
    r = np.log(x.b.close.values / x.price)
    output = []
    for trial in range(20):
        idx = draw(rng, 100, 10)
        if not trial:
            actual = generate(data, idx, rng, 0)
            for a, b in zip(
                actual, [feed[0][idx], feed[1][idx], x.mh[idx[:, ::12] // 12]], strict=True
            ):
                np.testing.assert_array_equal(a, b)
        v = r[idx]
        rms = np.sqrt(np.mean(v.reshape(len(idx), 170, 12) ** 2, axis=2)).repeat(12, 1)
        # Scenario generator only. Realized donor volatility never enters the trading rule.
        noise = rng.normal(size=v.shape) * rms
        altered = generate(data, idx, rng, 0.2)
        for scenario, tape, returns in [
            ("paired", None, v),
            ("new_news", altered, v),
            ("new_prices", None, (v + 0.5 * noise) / np.sqrt(1.25)),
            ("both", altered, (v + 0.5 * noise) / np.sqrt(1.25)),
            ("volatile", altered, 1.3 * (v + 0.5 * noise) / np.sqrt(1.25)),
        ]:
            o, c, targets = plans(x, feed, idx, idx, len(x.b), returns=returns, batch=tape)
            for name in ["armed", "against_all", "no_fade"]:
                result = metric(o, c, targets[name])
                output.append(result.assign(name=name, scenario=scenario))
    a = pd.concat(output, ignore_index=True)
    out = a.groupby(["scenario", "name"]).agg(
        n=("net", "size"),
        median=("sharpe", "median"),
        low=("sharpe", lambda a: a.quantile(0.05)),
        dd95=("dd", lambda a: a.quantile(0.95)),
        loss_pct=("net", lambda a: 100 * (a < 0).mean()),
        min_trades=("trades", "min"),
    )
    print(out.round(3))
    out.to_csv(OUT / "perturb.csv")


if __name__ == "__main__":
    main()
