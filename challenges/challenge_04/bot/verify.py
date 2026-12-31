"""Reconstruct development features, test paired differences and evaluate the frozen policy."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from challenges.challenge_03.bot.research import gains
from harness.common import digest, write
from harness.metrics import sharpe, summary
from harness.replay import tape
from harness.sim import PaperExchange

from .policy import RULE, Policy, prior_warning
from .research import BLOCK, CUT, OUT, ROOT, candidates, data, features, results

LOCK = OUT / "decision.json"


def identity():
    return {
        path: digest((ROOT / "challenges/challenge_04/bot" / path).read_bytes())
        for path in ("policy.py", "research.py")
    }


def verify_features(b, n, t):
    published = pd.read_csv(ROOT / "challenges/challenge_04/research/day_features.csv", parse_dates=["date"])
    assert (published.date.values == t.index.normalize().values).all()
    day = t.index

    def events(cat, window, s=None):
        rows = n.loc[(n.category == cat) & (n.window == window)]
        if s:
            rows = rows[rows.sentiment == s]
        val = np.where(rows.sentiment == "positive", 1, -1) if not s else np.ones(len(rows))
        return (
            pd.Series(val, index=rows.tradable_from_bar)
            .groupby(level=0)
            .sum()
            .reindex(day, fill_value=0)
            .to_numpy()
        )

    e = events("ENERGY_COSTS", "pre_open")
    sup = events("SUPPLY_DISRUPTION", "after_close")
    ip = events("INVENTORIES", "pre_open")
    ia = events("INVENTORIES", "after_close")
    checks = {
        "cw_inv_po_neg": events("INVENTORIES", "pre_open", "negative"),
        "cw_inv_ac_pos": events("INVENTORIES", "after_close", "positive"),
        "sec_phys_po": events("PHYSICAL_DEMAND", "pre_open"),
        "cw_inv_po": ip,
        "cw_inv_ac": ia,
        "cw_ene_po": e,
        "cw_sup_ac": sup,
        "lk_tight_minus_glut": e - sup + ia - ip,
        "lk_ene_sup_spread": e - sup,
        "lk_triangle_net": e - sup + ia,
        "lk_triangle_full": e - sup + ia - 0.5 * (ip + events("SUPPLY_DISRUPTION", "pre_open")),
    }
    for k, v in checks.items():
        np.testing.assert_array_equal(v, published[k])
    for end in [1200, 6252, 12000, 16752]:
        cropped = b.iloc[:end]
        pd.testing.assert_frame_equal(
            features(cropped, n[n.tradable_from_bar <= cropped.index[-1]]), t.iloc[: end // 12]
        )
    return list(checks)


def inputs(b, n, start):
    hist = SimpleNamespace(
        bars=b,
        news=n[
            (n.tradable_from_bar >= b.index[start])
            & (n.tradable_from_bar <= b.index[start + BLOCK - 1])
        ],
    )
    previous = n[
        (n.tradable_from_bar >= b.index[start - 12]) & (n.tradable_from_bar < b.index[start])
    ]
    first, initial, ticks = tape(hist, start)
    return first, initial, prior_warning(previous.to_dict("records")), ticks


def parity(b, n, start, plan):
    first, batch, warn, ticks = inputs(b, n, start)
    state = Policy(first, batch, warn)
    assert state.target == plan[start]
    q = [0]
    for msg in ticks:
        target = state.tick(msg)
        if target is not None:
            q.append(target)
    np.testing.assert_array_equal(q[1:], plan[start + 1 : start + BLOCK])
    return np.asarray(q)


def resample(series, keys, days=5):
    mats = np.stack([series["base", k] for k in keys]).reshape(len(keys), -1, 12 * days)
    rng = np.random.default_rng(42)
    n = mats.shape[1]
    blocks = BLOCK // (12 * days)
    w = rng.multinomial(blocks, np.ones(blocks) / blocks, size=(5000, n // blocks)).reshape(5000, n)
    length = n * 12 * days

    def scores(x):
        avg = w @ x.sum(2).T / length
        var = (w @ (x * x).sum(2).T / length - avg * avg) * length / (length - 1)
        return avg * np.sqrt(3024 / np.maximum(var, 1e-24))

    v = scores(mats)
    out = {
        k: np.quantile(v[:, 0] if i == 0 else v[:, 0] - v[:, i], [0.025, 0.975])
        for i, k in enumerate(keys)
    }
    # Common resampling across screened strategies under a zero-mean null.
    centered = mats - mats.mean(axis=(1, 2), keepdims=True)
    out["panel_p"] = (1 + (scores(centered).max(1) >= sharpe(mats[0].ravel())).sum()) / (len(w) + 1)
    return out


def report(b, n, t, plans, starts, stem):
    scores, series = results(b, plans, starts)
    chosen = plans[RULE]
    tape_rows = []
    paths = []
    for i, start in enumerate(starts):
        q = parity(b, n, start, chosen)
        bars = b.iloc[start : start + BLOCK]
        path = PaperExchange().run(bars.open.values, bars.close.values, q)
        profits = gains(path)
        assert not path.rejected
        base = scores[
            (scores["case"] == "base") & (scores.rule == RULE) & (scores.fold == i + 1)
        ].iloc[0]
        np.testing.assert_allclose(path.returns, series["base", RULE][i], atol=1e-10)
        assert base.trades == path.trades
        paths.append(
            dict(
                start=base.start,
                **summary(path),
                net=path.equity[-1] - 1e6,
                wins=sum(profits > 0),
                without_top3=np.sort(profits)[:-3].sum(),
            )
        )
        detail = t.iloc[start // 12 : (start + BLOCK) // 12][
            ["stock", "revision", "warning", "demand"]
        ].copy()
        detail["fold"] = i + 1
        detail["lots"] = q[1::12]
        detail["net"] = np.diff(path.equity).reshape(-1, 12).sum(1)
        detail["move_bp"] = (bars.close.values[11::12] / bars.open.values[::12] - 1) * 1e4
        tape_rows.append(detail)
    pd.concat(tape_rows).to_csv(OUT / (stem + "_daily.csv"))
    pd.DataFrame(paths).to_csv(OUT / (stem + "_rounds.csv"), index=False)
    return scores, series, paths


def dev():
    b, n = data()
    t = features(b, n)
    checked = verify_features(b, n, t)
    plans = candidates(t)
    _, s, _ = report(b, n, t, plans, range(CUT - 8 * BLOCK, CUT, BLOCK), "dev")
    keys = [RULE] + [k for k in plans if k not in [RULE, "flat"]]
    write(
        OUT / "evidence.json",
        dict(
            features_checked=checked,
            rows=len(t),
            bars=8 * BLOCK,
            trials=len(plans),
            intervals={str(days): resample(s, keys, days) for days in [5, 10]},
        ),
    )
    print("independent features and all 16320 targets match")


def evaluate():
    lock = json.loads(LOCK.read_text())
    if lock["rule"] != RULE or lock["code"] != identity():
        raise ValueError("Unfrozen policy")
    b, n = data(final=True)
    t = features(b, n)
    chosen = candidates(t)[RULE]
    scores, series, r = report(b, n, t, {RULE: chosen}, [CUT], "holdout")
    scores.to_csv(OUT / "holdout.csv", index=False)
    b = b.iloc[CUT:]
    rng = np.random.default_rng(65)
    simulated = []
    q = chosen[CUT:].copy()
    q[0] = 0
    for _ in range(200):
        lost = rng.random(BLOCK) < 0.05
        i = rng.integers(1, BLOCK - 24)
        lost[i : i + 24] = True
        idx = np.maximum.accumulate(np.where(lost, 0, np.arange(BLOCK)))
        path = PaperExchange().run(b.open.values, b.close.values, q[idx])
        simulated.append(sharpe(path.returns))
    passed = bool(
        (scores.net > 0).all() and (scores.trades >= 8).all() and r[0]["without_top3"] > 0
    )
    final = dict(
        rule=RULE,
        code=identity(),
        round=r[0],
        passed=passed,
        intervals={str(days): resample(series, [RULE], days)[RULE] for days in [5, 10]},
        outage_sr_quantiles=np.quantile(simulated, [0.05, 0.5, 0.95]),
    )
    write(OUT / "holdout.json", final)
    print(scores.round(3).to_string(index=False))
    print(final)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--evaluate"]:
        evaluate()
    elif not sys.argv[1:]:
        dev()
    else:
        raise SystemExit("Use no arguments or --evaluate")
