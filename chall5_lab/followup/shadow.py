"""Paper-only forward comparison. No client, credentials or connection."""

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

from harness.clock import grouped, stamp
from harness.sim import PaperExchange

from ..extensions.paths import inputs
from ..extensions.priority import Priority
from ..extensions.search import STARTS, context
from .confirm import sr
from .manage import features, variant_paths
from .monte import build


def targets(x, warm, first, opening, ticks):
    hist = build(x)[0][warm - 1259 : warm]
    previous = deque(np.convolve(hist, np.ones(60, dtype=int), mode="valid"), maxlen=1200)
    tail = deque(hist[-59:], maxlen=60)
    bot = Priority(first, x.b.close.values[warm - 61 : warm], opening)

    def update(bar, news):
        value = 0
        for row in news or []:
            if row["tradable_from_bar"] != bar:
                continue
            if row["sentiment"] not in ("positive", "negative"):
                raise ValueError("Unknown sentiment")
            value += round(row["strength"] * 1000) * (1 if row["sentiment"] == "positive" else -1)
        tail.append(value)
        total = sum(tail)
        surprise = 1200 * total - sum(previous)
        previous.append(total)
        return surprise

    update(first, opening)
    accepted = False
    plans = [[0, 0, 0]]
    prices = []
    for i, msg in enumerate(ticks):
        if msg["step"] != i:
            raise ValueError("Require uninterrupted game steps")
        prices.append(msg["mid"])
        q = bot.tick(msg)
        if q is None:
            continue
        surprise = update(bot.bar, msg.get("news"))
        if bot.expiry == i + 1 + 60:
            accepted = bot.fade * surprise <= 0
        no_fade = 4 * bot.inventory or bot.headlines
        plans.append([q, q if accepted else no_fade, no_fade])
    if len(prices) != 2040 or len(plans) != 2040:
        raise ValueError("Require a complete 2040-bar feed")
    return np.asarray(prices), np.array(plans).T


def test(x):
    ctx = context(x)
    lookup = grouped(x.n)
    f = features(x)
    for day in STARTS:
        s = day * 12
        first = stamp(x.b.index[s])
        tape = [
            dict(
                step=i,
                mid=float(x.b.close.iat[j]),
                news=lookup.get(stamp(x.b.index[j + 1]), []) if i < 2039 else [],
            )
            for i, j in enumerate(range(s, s + 2040))
        ]
        _, p = targets(x, s, first, lookup[first], tape)
        q = variant_paths(x, ctx, f, day)
        for ref, z in zip(["armed", "against_all"], p[:2], strict=True):
            np.testing.assert_array_equal(z, q[ref])
        np.testing.assert_array_equal(
            p[2],
            np.where(
                abs(p[0]) == 4,
                p[0],
                np.r_[0, np.repeat(x.mh[day : day + 170] * (x.vol[day : day + 170] <= 50), 12)[1:]],
            ),
        )
    print("Three rules matched 6,120 decisions each")


def evaluate(x, path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    (ready,) = [m for m in records if m["kind"] == "ready"]
    if ready["first"] != "2026-12-21 08:00":
        raise ValueError("Wrong round")
    ticks = [m["message"] for m in records if m["kind"] == "tick"]
    if len(ticks) != 2040:
        raise ValueError("Incomplete or duplicated tick history. No forward comparison.")
    c, paths = targets(x, len(x.b), ready["first"], ready["news"], ticks)
    o = np.r_[x.b.close.iat[-1], c[:-1]]
    for name, q in zip(["armed", "against_all", "no_fade"], paths, strict=True):
        for lag in [0, 1]:
            r = PaperExchange().run(o, c, np.r_[0, q[:-1]] if lag else q)
            print(
                name,
                "delay",
                lag,
                "paper Sharpe",
                round(sr(r.returns), 3),
                "trades",
                r.trades,
                "net",
                round(r.equity[-1] - 1e6, 2),
            )


if __name__ == "__main__":
    x = inputs()
    if len(sys.argv) == 1:
        test(x)
    else:
        evaluate(x, Path(sys.argv[1]))
