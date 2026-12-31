"""Run development, then freeze the candidate order before scoring the test block."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from harness.common import BARS, digest, read, release, versions, write
from harness.inference import multiple_tests
from harness.metrics import sharpe
from harness.replay import tape
from harness.sim import outage

from .research import (
    BLOCK,
    CHALLENGE,
    COUNT,
    END,
    OUT,
    START,
    candidates,
    development,
    evaluate,
    frame,
    run,
    source,
)
from .rules import FINALISTS, Policy

SEED = 4218


def identity(h):
    files = [Path(__file__).parent / file for file in ("rules.py", "research.py", "verify.py")]
    return dict(
        client_and_harness=release(),
        files={f.name: digest(f.read_bytes()) for f in files},
        versions=versions(),
        source=h.audit["hashes"],
        challenge=CHALLENGE,
        day_cut=END,
        seed=SEED,
        priority=list(FINALISTS),
        requirements="Each of seven development blocks and final block positive net under base, doubled fee, delay, and combined stress. At least 8 completed trades in each. First qualifying candidate only.",
    )


def passed(rows, name):
    a = rows[rows.rule == name]
    return bool(len(a) and (a.trades >= 8).all() and (a.pnl > 0).all() and (a.rejected == 0).all())


def boot(r, seed):
    rng = np.random.default_rng(seed)
    days = r.reshape(-1, 12)
    out = {}
    for size in [5, 10]:
        blocks = days.reshape(-1, size * 12)
        weights = rng.multinomial(len(blocks), np.ones(len(blocks)) / len(blocks), size=10000)
        avg = weights @ blocks.sum(axis=1) / len(r)
        var = (weights @ (blocks**2).sum(axis=1) / len(r) - avg**2) * len(r) / (len(r) - 1)
        valid = var > 0
        sr = np.sqrt(3024) * avg[valid] / np.sqrt(var[valid])
        out[str(size)] = dict(
            valid=int(valid.sum()),
            interval=np.quantile(sr, [0.025, 0.975]),
            positive=np.mean(sr > 0),
        )
    return out


def diagnostics():
    with np.load(OUT / "development_paths.npz") as arr:
        names = arr.files
        panel = np.column_stack([arr[k] for k in names])
        test = multiple_tests(panel, 5000, SEED)
        out = {}
        for name in FINALISTS:
            x = arr[name]
            out[name] = dict(
                sharpe=sharpe(x),
                bootstrap=boot(x, SEED),
                stepdown_p=test["stepdown"][names.index(name)],
                versus_passive=np.mean(x - arr["passive"]) * 1e4,
            )
    write(
        OUT / "diagnostics.json",
        dict(
            candidates=len(names),
            rules=out,
            scope="Familywise test covers the recorded rule panel only. Earlier exploratory feature searches are not included.",
        ),
    )


def freeze():
    development()
    h = source()
    rows = pd.read_csv(OUT / "development_folds.csv")
    assert all(passed(rows, n) for n in FINALISTS)
    diagnostics()
    seal = identity(h)
    dest = OUT / "lock.json"
    if dest.exists() and read(dest) != seal:
        raise RuntimeError("Do not replace the original locked evaluation")
    write(dest, seal)
    print("Candidate order frozen", digest(seal), flush=True)


def parity(h, plans):
    elapsed = []
    for k in range(COUNT + 1):
        first = (START + k * BLOCK) * 12
        bar, initial, ticks = tape(h, first)
        policy = Policy(h.bars.iloc[:first], bar, initial)
        actual = {n: [0] for n in FINALISTS}
        for tick in ticks:
            begin = perf_counter()
            pred = policy.on_bar(tick)
            elapsed.append((perf_counter() - begin) * 1000)
            if pred is not None:
                for n in FINALISTS:
                    actual[n].append(pred[n])
        for n in FINALISTS:
            expect = plans[n][first : first + BARS].copy()
            expect[0] = 0
            np.testing.assert_array_equal(actual[n], expect, err_msg=f"{k} {n}")
    return float(np.percentile(elapsed, 95))


def sealed():
    lock = read(OUT / "lock.json")
    h = source(True)
    if lock != identity(h):
        raise ValueError("Changed rules or input")
    d = frame(h)
    plans = {k: v for k, v in candidates(h, d).items() if k in FINALISTS}
    latency = parity(h, plans)
    dev = pd.read_csv(OUT / "development_folds.csv")
    rows, _, paths = evaluate(h.bars, plans, [COUNT])
    rows.to_csv(OUT / "held_out.csv", index=False)
    selected = next((n for n in FINALISTS if passed(dev, n) and passed(rows, n)), "flat")
    result = dict(
        lock=digest(lock), rule=selected, p95_ms=latency, bars=BARS, parity=True, holdout={}
    )
    prices = h.bars.iloc[-BARS:]
    for name in FINALISTS:
        q = plans[name][-BARS:].copy()
        q[0] = 0
        base = run(prices, q)
        results = []
        for j in range(100):
            o = run(prices, q, blocked=outage(BARS, SEED + j))
            results.append([sharpe(o.returns), o.trades])
        result["holdout"][name] = dict(
            bootstrap=boot(paths[name, "base"][0], SEED),
            outage_sr_quantiles=np.quantile(np.array(results)[:, 0], [0.05, 0.50, 0.95]),
            outage_min_trades=min(v[1] for v in results),
        )
        pd.DataFrame(
            dict(target=q, equity=base.equity[1:], returns=base.returns, mid=prices.close)
        ).to_csv(OUT / f"{name}_replay.csv")
        pd.DataFrame(base.fills).to_csv(OUT / f"{name}_fills.csv", index=False)
    write(OUT / "selection.json", result)
    print(
        rows[
            [
                "rule",
                "scenario",
                "sharpe",
                "pnl",
                "trades",
                "hit_rate",
                "drawdown_pct",
                "without_best3",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(selected, latency)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["freeze", "sealed"])
    {"freeze": freeze, "sealed": sealed}[p.parse_args().step]()
