"""Compare execution and risk changes without touching the online worker."""

from pathlib import Path

import numpy as np
import pandas as pd

from challenges.challenge_04.lab.links import links
from challenges.challenge_04.lab.policy import RULE
from challenges.challenge_04.lab.search import paths, sr
from challenges.challenge_04.lab.tapes import books

OUT = Path(__file__).resolve().parent / "results"


def targets(args):
    b, _n, _f, r = args
    q = links(*args)[RULE].reshape(-1, 12).astype(int)
    s = np.sign(q)
    a = q[:, 0]
    prev = np.roll(a, 1)
    prev[0] = 0
    prev[36::170] = 0
    data = {"armed": q}
    # Each daily move is measured only to the preceding close (equal to this open).
    op = b.open.values.reshape(-1, 12)
    move = s * (op / op[:, 0, None] - 1) * 1e4
    hour = np.arange(12)
    active = np.abs(q) == 1
    for h in [2, 4, 6, 8, 10]:
        late = hour >= h
        for size in (50, 100):
            loss = late & (move[:, [h]] <= -size)
            win = late & (move[:, [h]] >= size)
            key = f"_{h}h_{size}bp"
            for k, z in dict(
                add_dip=np.where(loss & active, 2 * s, q),
                take_gain=np.where(win, 0, q),
                cut_loss=np.where(loss, 0, q),
                trim_gain=np.where(win, s, q),
                add_momentum=np.where(win & active, 2 * s, q),
                fade=np.where(win, 0, np.where(loss & active, 2 * s, q)),
            ).items():
                data[k + key] = z
        data[f"late_add_{h}h"] = np.where(late & active, 2 * s, q)
        data[f"late_trim_{h}h"] = np.where(late, s, q)
    for threshold in [75, 125, 175]:
        for k, test in [
            ("stop", move <= -threshold),
            ("target", move >= threshold),
            ("trail", np.maximum.accumulate(move, axis=1) - move >= threshold),
        ]:
            data[f"{k}_{threshold}bp"] = np.where(np.maximum.accumulate(test, axis=1), 0, q)
    for h in [1, 2, 3]:
        # Wait to cross the spread only on exposure increases. Reductions are immediate.
        for key, test in [
            ("long", a > 0),
            ("new_long", (a > 0) & (prev <= 0)),
            ("weak_long", a == 1),
            ("weak", abs(a) == 1),
            ("size", abs(a) == 2),
            ("both", a != 0),
        ]:
            start = np.sign(a) * np.where(prev * a > 0, np.minimum(abs(prev), abs(a)), 0)
            if key == "size":
                start = np.sign(a) * np.maximum(1, abs(start))
            data[f"delay_{key}_{h}h"] = np.where((hour < h) & test[:, None], start[:, None], q)
        data[f"am_short_{h}h"] = np.where((hour < h) & (q < 0), -2, q)
        data[f"pm_long_{h}h"] = np.where((hour >= 12 - h) & (q > 0), 2, q)
        data[f"pm_trim_{h}h"] = np.where((hour >= 12 - h) & (q > 0), 0, q)
    for k, m in [
        ("long", a > 0),
        ("short", a < 0),
        ("repeat", a * prev > 0),
        ("flip", a * prev < 0),
        ("fromflat", prev == 0),
    ]:
        data["boost_" + k] = np.where(m[:, None], 2 * s, q)
        data["trim_" + k] = np.where(m[:, None], s, q)
    first = np.maximum(0, np.arange(len(a)) - 1)
    prior_ret = r.values[first].copy()
    prior_ret[0] = 0
    for length in [10, 20, 60]:
        rv = r.shift().rolling(length).std().fillna(150).values
        for bound in [120, 150, 180]:
            data[f"vol_limit_{length}_{bound}"] = np.where(rv[:, None] > bound, s, q)
    for size in [50, 100, 150]:
        for k, t in [
            ("exhaust", prior_ret * np.sign(a) > size),
            ("reversal", prior_ret * np.sign(a) < -size),
        ]:
            data[f"trim_{k}_{size}"] = np.where(t[:, None], s, q)
            data[f"boost_{k}_{size}"] = np.where(t[:, None], 2 * s, q)
    return {k: v.ravel().astype("int8") for k, v in data.items()}


def evaluate(b, plans):
    groups = []
    for i in range(0, len(plans), 32):
        names = list(plans)[i : i + 32]
        q = np.stack([plans[k] for k in names])
        assert np.max(abs(q)) <= 2
        op = b.open.values[432:].reshape(9, 2040)
        half = b.avg_spread_usd.values[432:].reshape(9, 2040) / 2
        frame = pd.DataFrame(index=names)
        for label, fee, delay in [
            ("base", 2.5, 0),
            ("lag", 2.5, 1),
            ("stress", 5, 1),
            ("spread", half / op * 1e4, 0),
            ("wide", (half + 0.5) / op * 1e4, 0),
        ]:
            y = paths(b, q, fee, delay)
            for key, v in [
                ("past", y[:, :8]),
                ("dev", y[:, 6:8]),
                ("last", y[:, 8:]),
                ("recent", y[:, 6:]),
            ]:
                frame[label + "_" + key] = sr(v.reshape(len(q), -1))
            frame[[label + str(i + 1) for i in range(9)]] = sr(y)
        groups.append(frame)
    return pd.concat(groups)


def run(build, stem):
    tables = {}
    for name, args in books().items():
        df = evaluate(args[0], build(args))
        df.to_csv(OUT / f"{stem}_{name[0]}.csv")
        tables[name[0]] = df
    # Exclude the final 170 from the ranking. All histories were previously inspected.
    z = pd.concat({k: df - df.loc["armed"] for k, df in tables.items()}, axis=1)
    ranking = pd.DataFrame(
        {
            f"{tape}_{case}_{seg}": z[tape, case + "_" + seg]
            for tape in tables
            for case in ["base", "stress", "wide"]
            for seg in ["dev", "past"]
        }
    )
    rank = ranking.mean(axis=1) * 0.6 + ranking.min(axis=1) * 0.4
    summary = pd.DataFrame(dict(rank=rank, minimum=ranking.min(axis=1)))
    for tape in tables:
        for seg in ["past", "dev", "last", "recent"]:
            for case in ["base", "stress", "wide"]:
                summary[tape + "_" + case + "_" + seg] = z[tape, case + "_" + seg]
    summary = summary.sort_values("rank", ascending=False)
    summary.to_csv(OUT / f"{stem}_deltas.csv")
    print(len(summary))
    print(
        summary.filter(regex="rank|minimum|base_(dev|last)|stress_recent")
        .head(10)
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    run(targets, "execution")
