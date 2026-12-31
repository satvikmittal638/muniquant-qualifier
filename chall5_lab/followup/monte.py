"""Resample joint C5 paths, including the entire eligible headline batch for each bar."""

import numpy as np
import pandas as pd

from ..extensions.paths import inputs
from ..extensions.priority import Priority
from ..extensions.search import STARTS, context
from .manage import features, variant_paths
from .prelaunch import OUT

HOURS = 2040
NAMES = ["armed", "against_all", "no_fade", "no_missing", "inventory_only"]
SEED = 512673


def draw(rng, n, days):
    # Start on Mondays. Use moving blocks with five-day stride.
    j = rng.integers(0, (510 - days) // 5 + 1, size=(n, (170 + days - 1) // days))
    return ((1056 + j * 5)[:, :, None] * 12 + np.arange(days * 12)).reshape(n, -1)[:, :HOURS]


def roll(z, n):
    cs = np.cumsum(np.pad(z, ((0, 0), (1, 0))), axis=1)
    return cs[:, n:] - cs[:, :-n]


def build(x):
    # Each index identifies a full publication batch. Compress repeated draws losslessly
    # for the fields the strategies use. Test directly against the raw text feed below.
    g = x.n.copy()
    g["signed"] = np.where(g.sentiment == "positive", 1, -1) * (g.strength * 1000).round().astype(
        int
    )

    def agg(z):
        return z.groupby("tradable_from_bar").signed.sum().reindex(x.b.index, fill_value=0).values

    signal = agg(g)
    inventory = agg(g[g.category == "INVENTORIES"]) - 400
    inventory = np.where((x.b.index.hour == 8) & (abs(inventory) >= 1000), np.sign(inventory), 0)
    assert np.array_equal(inventory, x.inv)
    return signal, inventory


def plans(x, feed, px, news, warm, returns=None, batch=None):
    h, inventory = feed
    n = len(px)
    # Rebase returns on the latest C5 close. Snap to the qualifier price grid.
    r = np.log(x.b.close.to_numpy() / x.price)[px]
    if returns is not None:
        r = returns
    initial = x.b.close.iat[warm - 1]
    closes = np.rint(2 * initial * np.exp(np.cumsum(r, axis=1))) / 2
    hist = np.broadcast_to(x.b.close.values[warm - 61 : warm], (n, 61))
    prices = np.column_stack([hist, closes])
    o = prices[:, 60:-1]
    move = o / prices[:, :-61] - 1
    vol = np.sqrt(roll((1e4 * np.diff(np.log(prices[:, :-1]), axis=1)) ** 2, 60)[:, ::12] / 60)
    if batch is None:
        signed, inv, missing = h[news], inventory[news], x.mh[news[:, ::12] // 12]
    else:
        signed, inv, missing = batch
        inv = inv.copy()
    mh = np.repeat(missing * (vol <= 50), 12, axis=1)
    inv[:, 0] = mh[:, 0] = 0
    # Rebuild rolling news surprise across block boundaries, including the opening batch.
    tape = np.column_stack([np.broadcast_to(h[warm - 1259 : warm], (n, 1259)), signed])
    total = roll(tape, 60)
    surprise = 1200 * total[:, 1200:] - roll(total[:, :-1], 1200)
    # Greedy nonoverlapping 60-bar entries. Jump directly to eligible breakouts.
    hit = abs(move) > 0.05 + 1e-12
    hit[:, 0] = False
    nearest = np.minimum.accumulate(np.where(hit, np.arange(HOURS), HOURS)[:, ::-1], axis=1)[
        :, ::-1
    ]
    fade = np.zeros_like(inv)
    filtered = fade.copy()
    start = nearest[:, 0]
    while np.any(start < HOURS):
        rows = np.flatnonzero(start < HOURS)
        ix = start[rows]
        side = -np.sign(move[rows, ix]).astype(int)
        slots = np.minimum(ix[:, None] + np.arange(60), HOURS - 1)
        fade[rows[:, None], slots] = side[:, None]
        filtered[rows[:, None], slots] = (side * (side * surprise[rows, ix] <= 0))[:, None]
        start = np.where(
            start + 60 < HOURS, nearest[np.arange(n), np.minimum(start + 60, HOURS - 1)], HOURS
        )

    def combine(bg):
        return np.where(inv != 0, 4 * inv, bg)

    return (
        o,
        closes,
        dict(
            zip(
                NAMES,
                [
                    combine(np.where(fade, fade, mh)),
                    combine(np.where(filtered, filtered, mh)),
                    combine(mh),
                    combine(fade),
                    4 * inv,
                ],
                strict=True,
            )
        ),
    )


def sample(x, px, news, o, c, targets):
    # Materialize one complete simulated feed for inspection and replay through live code.
    dates = pd.bdate_range("2026-12-21", periods=170)
    t = dates.repeat(12) + pd.to_timedelta(np.tile(np.arange(8, 20), 170), unit="h")
    raw = x.b.iloc[px].copy()
    high = np.maximum(np.rint(2 * o * raw.high.values / raw.open.values) / 2, np.maximum(o, c))
    low = np.minimum(np.rint(2 * o * raw.low.values / raw.open.values) / 2, np.minimum(o, c))
    frame = pd.DataFrame(
        dict(
            timestamp=t,
            source=raw.index,
            open=o,
            high=high,
            low=low,
            close=c,
            volume=raw.volume_lots.values,
            spread=raw.avg_spread_usd.values,
            **targets,
        )
    )
    frame.to_csv(OUT / "example_prices.csv", index=False)
    selected = pd.DataFrame(dict(src=x.b.index[news], bar=t)).merge(
        x.n, left_on="src", right_on="tradable_from_bar", how="inner"
    )
    selected["timestamp"] += selected.bar - selected.src
    selected["tradable_from_bar"] = selected.bar
    selected["source_id"] = selected.news_id
    selected["news_id"] = ["MC" + str(i) for i in range(len(selected))]
    selected = selected.drop(columns=["bar", "src", "k"]).sort_values("timestamp")
    assert (selected.timestamp < selected.tradable_from_bar).all()
    selected.to_csv(OUT / "example_headlines.csv", index=False, date_format="%Y-%m-%d %H:%M")
    selected["tradable_from_bar"] = selected.tradable_from_bar.dt.strftime("%Y-%m-%d %H:%M")
    batches = {k: v.to_dict("records") for k, v in selected.groupby("tradable_from_bar")}
    times = t.strftime("%Y-%m-%d %H:%M")
    live = Priority(times[0], x.b.close.values[-61:], batches[times[0]])
    for i in range(HOURS - 1):
        q = live.tick(
            dict(
                step=i,
                mid=float(c[i]),
                news=batches.get(times[i + 1], []),
                qualifier={"bar": times[i], "next_bar": times[i + 1]},
            )
        )
        assert q == targets["armed"][i + 1], i
    print("Verified complete synthetic feed", len(selected), "stories", flush=True)


def metric(o, c, t, fee=2.5, lag=False, valid=None):
    q = np.pad(t[:, :-1], ((0, 0), (1, 0))) if lag else t
    if valid is not None:
        # Missed opportunities keep the old position. Catch up at the next fresh tick.
        q = np.take_along_axis(q, valid, axis=1)
        # If opposite opening positions follow a long outage only one clip is attempted here.
        for i in np.flatnonzero((abs(np.diff(q, axis=1)) > 5).any(0)) + 1:
            q[:, i] = q[:, i - 1] + np.clip(q[:, i] - q[:, i - 1], -5, 5)
    dq = abs(np.diff(q, prepend=0, axis=1))
    assert dq.max() <= 5
    pnl = 25 * ((c - o) * q - o * fee / 1e4 * dq)
    eq = np.column_stack([np.full(len(t), 1e6), 1e6 + np.cumsum(pnl, axis=1)])
    assert np.all((25 * abs(q) * o * (1 + fee / 1e4) <= eq[:, :-1]) | (dq == 0))
    ret = pnl / eq[:, :-1]
    sd = ret.std(1, ddof=1)
    sharpe = np.sqrt(3024) * ret.mean(1) / np.where(sd, sd, 1)
    trades = ((q != 0) & (q * np.pad(q[:, 1:], ((0, 0), (0, 1))) <= 0)).sum(1)
    dd = 100 * (1 - eq / np.maximum.accumulate(eq, axis=1)).max(1)
    return pd.DataFrame(dict(sharpe=sharpe, net=eq[:, -1] - 1e6, dd=dd, trades=trades))


def main():
    x = inputs()
    feed = build(x)
    f = features(x)
    ctx = context(x)
    for d in STARTS:
        ix = np.arange(2040)[None, :] + 12 * d
        o, c, targets = plans(x, feed, ix, ix, 12 * d)
        np.testing.assert_array_equal(o[0], x.price[ix[0]])
        expected = variant_paths(x, ctx, f, d)
        for name in NAMES[:2]:
            np.testing.assert_array_equal(targets[name][0], expected[name])
    rng = np.random.default_rng(SEED)
    output = []
    for days, paths in [(10, 5000), (5, 2500), (20, 2500)]:
        for off in range(0, paths, 125):
            px = draw(rng, 125, days)
            alt = draw(rng, 125, days)
            mix = np.where(np.repeat(rng.random((125, 17)) < 0.5, 120, axis=1), px, alt)
            fresh = rng.random(px.shape) > 0.1
            lost = rng.integers(1, HOURS - 24, len(px))
            fresh[np.arange(125)[:, None], lost[:, None] + np.arange(24)] = False
            valid = np.maximum.accumulate(np.where(fresh, np.arange(HOURS), 0), axis=1)
            for mode, news in [("paired", px), ("half_broken", mix), ("unlinked", alt)][
                : 3 if days == 10 else 1
            ]:
                o, c, plans_by_name = plans(x, feed, px, news, len(x.b))
                if days == 10 and off == 0 and mode == "paired":
                    sample(
                        x, px[0], news[0], o[0], c[0], {k: v[0] for k, v in plans_by_name.items()}
                    )
                for name, q in plans_by_name.items():

                    def add(scenario, result, name=name, off=off, days=days):
                        output.append(
                            result.assign(
                                name=name,
                                scenario=scenario,
                                days=days,
                                draw=off + np.arange(len(result)),
                            )
                        )

                    add(mode, metric(o, c, q))
                    if days == 10 and mode == "paired" and name in NAMES[:2]:
                        add("missed", metric(o, c, q, valid=valid))
                        add("delayed", metric(o, c, q, lag=True))
                        add("stress", metric(o, c, q, fee=5, lag=True, valid=valid))
        print(days, "days", paths, "paths", flush=True)
    df = pd.concat(output, ignore_index=True)
    df.to_csv(
        OUT / "monte_paths.csv.gz",
        index=False,
        float_format="%.8g",
        compression={"method": "gzip", "compresslevel": 1, "mtime": 0},
    )
    rows = []
    for (days, scenario), part in df.groupby(["days", "scenario"]):
        base = part[part.name == "armed"].sort_values("draw").sharpe.values
        for name, a in part.groupby("name"):
            rows.append(
                dict(
                    days=days,
                    scenario=scenario,
                    name=name,
                    n=len(a),
                    loss_pct=100 * (a.net < 0).mean(),
                    under8_pct=100 * (a.trades < 8).mean(),
                    min_trades=a.trades.min(),
                    sr05=a.sharpe.quantile(0.05),
                    median=a.sharpe.median(),
                    sr95=a.sharpe.quantile(0.95),
                    dd95=a.dd.quantile(0.95),
                    net05=a.net.quantile(0.05),
                    net50=a.net.median(),
                    beats_armed_pct=100 * (a.sort_values("draw").sharpe.values > base).mean(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "monte.csv", index=False)
    print(out[out.name.isin(NAMES[:2])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
