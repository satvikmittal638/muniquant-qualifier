"""Evaluate the new rule against news_context using independent target construction."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from harness.common import BARS, digest, read, write
from harness.metrics import sharpe
from harness.replay import tape
from harness.sim import matrix_eval, outage

from .adaptive import RULE, AdaptivePolicy, warm
from .context import RULE as INCUMBENT
from .context_check import STARTS, comparisons, release_id
from .feature_check import paired
from .research import OUT, SCENARIOS, evaluate, frame, hold, source
from .verify import SEED, identity, passed


def candidates(h):
    current = comparisons(h)[INCUMBENT]
    d = frame(h)
    n = h.news

    def exists(category, window, sign):
        matches = n[(n.category == category) & (n.window == window) & (n.sentiment == sign)]
        return d.index.isin(matches.tradable_from_bar).astype(int)

    g = exists("GEOPOLITICS", "after_close", "positive")
    r = exists("PRODUCTION", "pre_open", "negative")
    daily = (d.weekday * d.day_bp - 5 * d.weekday.abs()).shift()

    def calendar(w=120, cut=3):
        sample = daily.rolling(w)
        score = sample.mean() / sample.std() * np.sqrt(w)
        return d.weekday * (score > cut)

    def sizes(signals, delay=0, limit=60):
        cap = np.where(d.risk > limit, 1, 2)
        return hold(np.clip(np.asarray(signals), -cap, cap), delay)

    wk = calendar()
    p = {INCUMBENT: current}
    for name, core in {
        "equal": d.t + d.m,
        "tilt": 2 * d.t + d.m,
        "tie": d.t + d.pair + d.m * (d.t == 0),
        "one": np.sign(d.t + d.m),
    }.items():
        for side, vote in {
            "both": r + g,
            "positive": (r + g) * (core >= 0),
            "rare": r,
            "geo": g,
            "none": 0,
        }.items():
            key = "adaptive_open" if (name, side) == ("equal", "positive") else f"{name}_{side}"
            p[key] = sizes(core + vote + wk)
    basic = d.t + d.m + (r + g) * (d.t + d.m >= 0)
    p["no_calendar"] = sizes(basic)
    p["always_calendar"] = sizes(basic + d.weekday)
    p["late"] = sizes(basic + wk, 1)
    p["no_vol_cap"] = sizes(basic + wk, 0, 999)
    p["calendar_only"] = sizes(wk)
    for window in (60, 90, 120, 170):
        for t in (2, 2.5, 3, 3.5):
            p[f"window{window}_t{t}"] = sizes(basic + calendar(window, t))
    vol = h.bars.volume_lots.to_numpy().reshape(-1, 12)
    closes = h.bars.close.to_numpy().reshape(-1, 12)
    starts = h.bars.open.to_numpy()[::12]
    initial = p["adaptive_open"][::12]
    for hours in (2, 3, 4, 6):
        totals = pd.Series(vol[:, :hours].sum(axis=1))
        for days in (10, 20, 40, 60):
            above = (totals > totals.shift().rolling(days).median()).to_numpy()
            confirm = (closes[:, hours - 1] - starts) * initial > 0
            enlarge = above & confirm & (abs(initial) == 1) & (d.risk.to_numpy() <= 60)
            name = RULE if (hours, days) == (3, 20) else f"vol_{hours}_{days}"
            p[name] = p["adaptive_open"] + hold(enlarge * initial, hours)
    return p


def parity(h, expected):
    latencies = []
    for start in STARTS:
        first, initial, ticks = tape(h, start)
        past = h.prefix(start)
        p = AdaptivePolicy(past.bars, first, initial, warm(past))
        actual = [0]
        for msg in ticks:
            begin = perf_counter()
            result = p.on_bar(msg)
            latencies.append((perf_counter() - begin) * 1000)
            if result is not None:
                actual.append(result[RULE])
        target = expected[start : start + BARS].copy()
        target[0] = 0
        np.testing.assert_array_equal(actual, target)
    return np.percentile(latencies, [50, 95, 99, 100])


def compare_recent(h, plans):
    rows = []
    for start in range(STARTS[-3], STARTS[-1] + 1, 60):
        b = h.bars.iloc[start : start + BARS]
        q = np.stack([x[start : start + BARS] for x in plans.values()])
        q[:, 0] = 0
        for fee, lag in [(2.5, 0), (5, 1)]:
            if lag:
                q[:, 1:] = q[:, :-1].copy()
            paths = matrix_eval(b.open.to_numpy(), b.close.to_numpy(), q, fee)
            for name, path in zip(plans, paths, strict=True):
                rows.append(
                    dict(
                        rule=name,
                        stress=lag,
                        start=str(b.index[0]),
                        sharpe=sharpe(path.returns),
                        trades=path.trades,
                    )
                )
    return pd.DataFrame(rows)


def outages(h, plans):
    paths = []
    for k, start in enumerate(STARTS):
        b = h.bars.iloc[start : start + BARS]
        t = np.stack([plans[rule][start : start + BARS] for rule in [INCUMBENT, RULE]])
        t[:, 0] = 0
        scenarios = []
        for i in range(100):
            indices = np.arange(BARS)
            indices[outage(BARS, SEED + 100 * k + i)] = 0
            scenarios.extend(t[:, np.maximum.accumulate(indices)])
        m = matrix_eval(b.open.to_numpy(), b.close.to_numpy(), scenarios)
        paths.append(np.array([x.returns for x in m]).reshape(100, 2, BARS))
    res = {}
    for n in (3, 8):
        sr = np.array(
            [[sharpe(x.ravel()) for x in trial] for trial in np.stack(paths[-n:], axis=2)]
        )
        res[str(n)] = dict(
            wins=sum(sr[:, 1] > sr[:, 0]), percentiles=np.percentile(sr, [5, 50, 95], axis=0)
        )
    return res


def signature():
    files = [
        Path(__file__),
        Path(__file__).with_name("adaptive.py"),
        OUT / "adaptive_folds.csv",
        OUT / "adaptive_summary.csv",
        OUT / "context_plan.json",
    ]
    return digest(dict(old=release_id(), new={p.name: digest(p.read_bytes()) for p in files}))


def validate(rows):
    for name in (INCUMBENT, RULE):
        a = rows[rows.rule == name]
        if not passed(rows, name) or sorted(zip(a.fold, a.scenario, strict=True)) != sorted(
            (i, s) for i in range(1, 9) for s in SCENARIOS
        ):
            raise ValueError("Missing evidence, loss or trading constraint violation")


def main():
    h = source(True)
    if (
        identity(h) != read(OUT / "lock.json")
        or release_id() != read(OUT / "context_plan.json")["fingerprint"]
    ):
        raise ValueError("Changed input")
    tests = candidates(h)
    latency = parity(h, tests[RULE])
    rows, stats, paths = evaluate(h.bars, tests, range(8))
    validate(rows)
    rows.to_csv(OUT / "adaptive_folds.csv", index=False)
    stats.to_csv(OUT / "adaptive_summary.csv", index=False)
    rolling = compare_recent(h, tests)
    rolling.to_csv(OUT / "adaptive_windows.csv", index=False)
    parts = []
    evidence = {}
    for scenario in SCENARIOS:
        for name in tests:
            returns = np.array(paths[name, scenario])
            parts.append(
                dict(
                    rule=name,
                    scenario=scenario,
                    early=sharpe(returns[:5].ravel()),
                    recent=sharpe(returns[-3:].ravel()),
                    last=sharpe(returns[-1]),
                    worst=min(map(sharpe, returns)),
                )
            )
        evidence[scenario] = {}
        for count in (8, 3):
            a, b = [np.array(paths[k, scenario][-count:]) for k in [INCUMBENT, RULE]]
            lift = sharpe(b.ravel()) - sharpe(a.ravel())
            if lift <= 0:
                raise ValueError("No pooled improvement")
            evidence[scenario][str(count)] = dict(
                lift=lift,
                paired={str(days): paired(a, b, days) for days in (5, 10)},
                drop_one=[
                    sharpe(np.delete(b, i, axis=0).ravel())
                    - sharpe(np.delete(a, i, axis=0).ravel())
                    for i in range(count)
                ],
            )
    pd.DataFrame(parts).to_csv(OUT / "adaptive_regimes.csv", index=False)
    proof = dict(
        rule=RULE,
        base=INCUMBENT,
        exploratory=True,
        fingerprint=signature(),
        evidence=evidence,
        outages=outages(h, tests),
        latency_ms=latency,
        replay_bars=BARS * 8,
    )
    write(OUT / "adaptive_plan.json", proof)
    print(stats[stats.rule.isin([INCUMBENT, RULE])].round(3).to_string(index=False))
    print(proof["outages"], proof["evidence"]["base"]["3"])


if __name__ == "__main__":
    main()
