"""Offline paired tests of opening-news composition and volatility sizing."""

from pathlib import Path

import numpy as np

from harness.common import BARS, digest, read, write
from harness.metrics import sharpe
from harness.replay import tape
from harness.sim import matrix_eval, outage

from .context import PREVIOUS, RULE, ContextPolicy
from .feature_check import fingerprint, paired, plans
from .research import BLOCK, COUNT, OUT, SCENARIOS, START, evaluate, frame, hold, source
from .verify import SEED, identity, passed

STARTS = [(START + i * BLOCK) * 12 for i in range(COUNT + 1)]


def comparisons(h):
    previous = plans(h)[PREVIOUS]
    d = frame(h)
    n = h.news
    pre = n[n.window == "pre_open"]
    after = n[n.window == "after_close"]
    prod = after[(after.category == "PRODUCTION") & (after.sentiment == "positive")]

    def counts(x):
        return x.groupby("tradable_from_bar").size().reindex(d.index, fill_value=0)

    valid = (counts(pre) > 0) & (counts(after) > 0)
    geo = counts(pre[pre.category == "GEOPOLITICS"])
    strength = (
        prod.groupby("tradable_from_bar").strength.sum().reindex(d.index, fill_value=0).round(6)
    )
    long = (valid & (geo >= 2) & (counts(prod) == 0)).astype(int)

    def cap(q, vol):
        return np.where(np.repeat((d.risk > vol).to_numpy(), 12), np.sign(q), q)

    def mix(vote, entry=1):
        return np.clip(previous + hold(vote, entry), -2, 2)

    p = {PREVIOUS: previous, "cap_only": cap(previous, 60), "long_only": mix(long)}
    for threshold in [0.35, 0.4, 0.5, 0.6, 0.65]:
        short = (valid & (geo < 2) & (strength >= threshold)).astype(int)
        s = long - short
        context = mix(s)
        if threshold == 0.5:
            p.update(
                short_only=mix(-short),
                context_alone=hold(s, 1),
                earlier=mix(s, 0),
                later=mix(s, 2),
                without_strength=mix(long - (valid & (geo < 2) & (counts(prod) > 0)).astype(int)),
            )
        p[f"uncapped_{threshold}"] = context
        for vol in [50, 60, 70]:
            key = RULE if (threshold, vol) == (0.5, 60) else f"s{threshold}_v{vol}"
            p[key] = cap(context, vol)
    return p


def parity(h, targets):
    for start in STARTS:
        first, initial, ticks = tape(h, start)
        policy = ContextPolicy(h.bars.iloc[:start], first, initial)
        actual = [0]
        for tick in ticks:
            result = policy.on_bar(tick)
            if result is not None:
                actual.append(result[RULE])
        np.testing.assert_array_equal(actual, targets[start : start + BARS])


def outages(h, tests):
    # An untradeable tick leaves holdings unchanged. Disconnected ticks are recovered for state.
    r = []
    for k, start in enumerate(STARTS):
        b = h.bars.iloc[start : start + BARS]
        q = np.stack([tests[name][start : start + BARS] for name in (PREVIOUS, RULE)])
        variants = []
        for seed in range(100):
            index = np.arange(BARS)
            index[outage(BARS, SEED + k * 100 + seed)] = 0
            variants.extend(q[:, np.maximum.accumulate(index)])
        paths = matrix_eval(b.open.to_numpy(), b.close.to_numpy(), variants)
        r.append(np.array([p.returns for p in paths]).reshape(100, 2, BARS))
    ss = np.array([[sharpe(row.ravel()) for row in seed] for seed in np.stack(r, axis=2)])
    return dict(
        pooled_p05_median_p95=np.quantile(ss, [0.05, 0.5, 0.95], axis=0),
        wins=int(sum(ss[:, 1] > ss[:, 0])),
    )


def release_id():
    files = [
        Path(__file__),
        Path(__file__).with_name("context.py"),
        OUT / "context_folds.csv",
        OUT / "context_summary.csv",
        OUT / "feature_plan.json",
    ]
    return digest(
        dict(previous=fingerprint(), files={p.name: digest(p.read_bytes()) for p in files})
    )


def check(rows):
    for name in (PREVIOUS, RULE):
        a = rows[rows.rule == name]
        if not passed(rows, name) or sorted(zip(a.fold, a.scenario, strict=True)) != sorted(
            (i, s) for i in range(1, COUNT + 2) for s in SCENARIOS
        ):
            raise ValueError("Invalid round evidence")


def main():
    h = source(True)
    if (
        read(OUT / "lock.json") != identity(h)
        or read(OUT / "feature_plan.json")["fingerprint"] != fingerprint()
    ):
        raise ValueError("Prior results changed")
    tests = comparisons(h)
    parity(h, tests[RULE])
    rows, stats, paths = evaluate(h.bars, tests, range(COUNT + 1))
    check(rows)
    rows.to_csv(OUT / "context_folds.csv", index=False)
    stats.to_csv(OUT / "context_summary.csv", index=False)
    evidence = {}
    for scenario in SCENARIOS:
        a, b = [np.array(paths[name, scenario]) for name in (PREVIOUS, RULE)]
        lift = sharpe(b.ravel()) - sharpe(a.ravel())
        omit = [
            sharpe(np.delete(b, i, axis=0).ravel()) - sharpe(np.delete(a, i, axis=0).ravel())
            for i in range(8)
        ]
        if min(omit) <= 0 or lift <= 0:
            raise ValueError("Fragile comparison")
        evidence[scenario] = dict(
            lift=lift,
            drop_one=omit,
            paired={str(w): paired(a, b, w) for w in (5, 10)},
            last3=[sharpe(v[-3:].ravel()) for v in (a, b)],
        )
    proof = dict(
        rule=RULE,
        base=PREVIOUS,
        exploratory=True,
        replay_bars=8 * BARS,
        evidence=evidence,
        outages=outages(h, tests),
        fingerprint=release_id(),
    )
    write(OUT / "context_plan.json", proof)
    print(stats[stats.rule.isin([RULE, PREVIOUS])].round(4).to_string(index=False))
    print(proof["outages"], proof["evidence"]["base"])


if __name__ == "__main__":
    main()
