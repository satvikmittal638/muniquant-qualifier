"""Lock the decision before evaluating the last simulated session."""

import argparse

import numpy as np
import pandas as pd

from harness.common import digest, read, write
from harness.metrics import summary

from .data import DAYS, HERE, OUT, SPLIT, load
from .policy import RULE
from .research import plans, run

LOCK = OUT / "selection.json"
STARTS = [SPLIT - 340, SPLIT - 170, SPLIT]


def decision():
    return dict(
        rule=RULE,
        first_reserved=SPLIT,
        last_exclusive=DAYS,
        criteria="Base and double-cost net positive with at least 8 trades and zero rejects. No substitute on failure.",
        files={
            name: digest((HERE / name).read_bytes())
            for name in ("data.py", "policy.py", "research.py", "validation.py")
        },
    )


def trials(b, q, lo):
    rows = []
    for label, args in {
        "base": (),
        "double": (5,),
        "late_both": (2.5, 1),
        "late_exit": (2.5, 0, 1),
    }.items():
        sim = run(b, q, lo, *args)
        daily = sim.equity[::12]
        pnl = np.diff(daily)
        active = pnl[sim.positions.reshape(-1, 12).any(axis=1)]
        assert len(active) == sim.trades
        rows.append(
            dict(
                start=lo,
                scenario=label,
                first=b.index[lo * 12],
                last=b.index[(lo + 170) * 12 - 1],
                net=pnl.sum(),
                hit_rate_pct=100 * (active > 0).mean(),
                ex_best_three=pnl.sum() - np.sort(active)[-3:].sum(),
                **summary(sim),
            )
        )
    return rows


def passed(df):
    d = df[df.scenario.isin(["base", "double"])]
    return len(d) == 2 and (d.net > 0).all() and (d.trades >= 8).all() and not d.rejected.any()


def freeze():
    b, n, _, a = load()
    q = plans(b, n, a)[RULE]
    for i in STARTS[:-1]:
        assert passed(pd.DataFrame(trials(b, q, i)))
    if LOCK.exists():
        assert read(LOCK) == decision()
    else:
        write(LOCK, decision())
    print(read(LOCK))


def main():
    if read(LOCK) != decision():
        raise RuntimeError("Release mismatch")
    b, n, _y, a = load(DAYS)
    daily = pd.read_csv(
        HERE.parent / "practice_chall/muniquant_qualifier_history 5/prices_daily.csv"
    )
    assert len(daily) == DAYS
    for col, how in [
        ("open", "first"),
        ("close", "last"),
        ("low", "min"),
        ("high", "max"),
        ("volume_lots", "sum"),
    ]:
        bars = b.groupby(b.index.normalize())[col].agg(how)
        np.testing.assert_array_equal(daily[col], bars.values)
    q = plans(b, n, a)[RULE]
    rows = []
    events = []
    for i in STARTS:
        rows.extend(trials(b, q, i))
        sim = run(b, q, i)
        pos = sim.positions[::12]
        z = b.iloc[i * 12 : (i + 170) * 12 : 12].copy()
        z["lots"] = pos
        z["fees"] = abs(pos) * 25 * (z.open + z.close) * 0.00025
        z["net"] = np.diff(sim.equity[::12])
        z["window"] = i
        np.testing.assert_allclose(z.net, pos * 25 * (z.close - z.open) - z.fees, atol=1e-7)
        events.append(z[["window", "open", "close", "lots", "fees", "net"]])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "evaluation.csv", index=False)
    pd.concat(events).to_csv(OUT / "daily.csv")
    ok = passed(df[df.start == SPLIT])
    write(OUT / "reserved.json", dict(selection=digest(decision()), passed=ok, rule=RULE))
    print(
        df[
            [
                "start",
                "scenario",
                "net",
                "sharpe",
                "trades",
                "hit_rate_pct",
                "fees",
                "return_pct",
                "drawdown_pct",
                "ex_best_three",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print("Passed:", ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    freeze() if parser.parse_args().freeze else main()
