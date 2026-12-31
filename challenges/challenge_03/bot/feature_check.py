"""Exploratory re-analysis of an already reviewed sample, offline only."""

from pathlib import Path

import numpy as np

from harness.common import BARS, digest, read, write
from harness.metrics import sharpe
from harness.replay import tape

from .news import RULE, NewsPolicy
from .research import BLOCK, COUNT, OUT, SCENARIOS, START, candidates, evaluate, frame, hold, source
from .verify import SEED, boot, identity, passed


def plans(h):
    base = candidates(h, frame(h))["staged"]
    day = h.bars.index[::12]
    pre = h.news.loc[h.news.window == "pre_open"]
    macro = pre[pre.category == "MACRO"]
    m = macro.sentiment.map({"positive": 1, "negative": -1}).groupby(macro.tradable_from_bar).sum()
    m = np.sign(m.reindex(day, fill_value=0).to_numpy())
    rare = pre[(pre.category == "PRODUCTION") & (pre.sentiment == "negative")]
    r = day.isin(rare.tradable_from_bar).astype(int)
    pair = np.repeat(base[6::12] != 0, 12)
    result = {
        "staged": base,
        "macro_alone": hold(m, 1),
        "production_alone": hold(r, 1),
        "extra_alone": hold(m + r, 1),
    }
    for entry in (0, 1):
        for key, v in [("macro", m), ("production", r), ("combined", m + r)]:
            name = RULE if entry and key == "combined" else f"{key}_{8 + entry}"
            result[name] = np.clip(base + hold(v, entry), -2, 2)
        result[f"paired_only_{8 + entry}"] = np.clip(base + hold(m, entry) * pair, -2, 2)
    return result


def replay(h, expected):
    for fold in range(COUNT + 1):
        start = (START + fold * BLOCK) * 12
        first, initial, ticks = tape(h, start)
        engine = NewsPolicy(h.bars.iloc[:start], first, initial)
        actual = [0]
        for msg in ticks:
            out = engine.on_bar(msg)
            if out is not None:
                actual.append(out[RULE])
        np.testing.assert_array_equal(actual, expected[start : start + BARS])


def paired(a, b, days):
    # Resample identical blocks in each round for both policies.
    rng = np.random.default_rng(SEED)
    x = np.stack([a, b]).reshape(2, len(a), -1, 12 * days)
    n = x.shape[2]
    counts = rng.multinomial(n, np.ones(n) / n, size=(10000, len(a))).reshape(10000, -1)
    total = x[0].size
    mu = counts @ x.sum(-1).reshape(2, -1).T / total
    m2 = counts @ (x**2).sum(-1).reshape(2, -1).T / total
    sr = mu * np.sqrt(3024 * (total - 1) / total / (m2 - mu**2))
    delta = sr[:, 1] - sr[:, 0]
    return dict(
        delta_interval=np.quantile(delta, [0.025, 0.975]), fraction_higher=(delta > 0).mean()
    )


def validate(rows):
    for name in ["staged", RULE]:
        x = rows[rows.rule == name]
        if not passed(rows, name) or sorted(zip(x.fold, x.scenario, strict=True)) != sorted(
            (i, s) for i in range(1, COUNT + 2) for s in SCENARIOS
        ):
            raise ValueError("Missing scenario, loss, rejection or insufficient trades")
    for scenario in SCENARIOS:
        s = rows[rows.scenario == scenario].groupby("rule").pnl.sum()
        if s[RULE] <= s["staged"]:
            raise ValueError("No aggregate net gain")


def fingerprint():
    files = [
        Path(__file__),
        Path(__file__).with_name("news.py"),
        OUT / "feature_folds.csv",
        OUT / "feature_summary.csv",
        OUT / "selection.json",
    ]
    return digest({p.name: digest(p.read_bytes()) for p in files})


def main():
    h = source(True)
    if identity(h) != read(OUT / "lock.json"):
        raise ValueError("Original lock mismatch")
    tests = plans(h)
    replay(h, tests[RULE])
    rows, summary, paths = evaluate(h.bars, tests, range(COUNT + 1))
    validate(rows)
    rows.to_csv(OUT / "feature_folds.csv", index=False)
    summary.to_csv(OUT / "feature_summary.csv", index=False)
    evidence = {}
    for scenario in SCENARIOS:
        a, b = [paths[n, scenario] for n in ("staged", RULE)]
        diff = sharpe(np.concatenate(b)) - sharpe(np.concatenate(a))
        if diff <= 0:
            raise ValueError("No pooled Sharpe improvement")
        omit = [
            sharpe(np.delete(b, i, axis=0).ravel()) - sharpe(np.delete(a, i, axis=0).ravel())
            for i in range(len(a))
        ]
        evidence[scenario] = dict(
            lift=diff,
            drop_one=omit,
            paired={str(d): paired(a, b, d) for d in (5, 10)},
            latest=boot(b[-1], SEED),
        )
    proof = dict(
        rule=RULE,
        base="staged",
        fingerprint=fingerprint(),
        replay_bars=(COUNT + 1) * BARS,
        exploratory=True,
        evidence=evidence,
    )
    write(OUT / "feature_plan.json", proof)
    print(summary[summary.rule.isin([RULE, "staged"])].round(3).to_string(index=False))
    print(evidence["base"])


if __name__ == "__main__":
    main()
