import zipfile

import numpy as np
import pytest

from harness.clock import merge_news, next_bar
from harness.common import PRACTICE
from harness.data import contents, load, parse
from harness.execution import Pacer, capacity
from harness.features import build
from harness.inference import by_fdr, effective_trials, partitions, uncertainty
from harness.metrics import challenge_total, points, sharpe
from harness.portfolio import optimise
from harness.replay import replay_block
from harness.selftest import pilot, prefix_test, synthetic
from harness.sim import PaperExchange, compare, matrix_eval
from harness.strategies import RULES
from harness.strategy import fit, targets


def test_market_identity(tmp_path, monkeypatch):
    import pandas as pd

    monkeypatch.setattr("harness.data.ROUNDS", tmp_path / "rounds")
    history = load(PRACTICE, "practice")
    archives = list(PRACTICE.parent.glob("*.zip"))
    if archives:
        archive = archives[0]
    else:
        archive = tmp_path / "muniquant_qualifier_history_practice_s01.zip"
        with zipfile.ZipFile(archive, "w") as z:
            for name, raw in contents(PRACTICE).items():
                z.writestr(f"muniquant_qualifier_history/{name}", raw)
    other = load(archive, "practice-zip")
    assert history.audit == other.audit
    pd.testing.assert_frame_equal(history.bars, other.bars, check_exact=True)
    pd.testing.assert_frame_equal(history.news, other.news, check_exact=True)
    assert other.root.is_dir() and (other.root / "input" / "prices_hourly.csv").is_file()
    assert history.root.parent != other.root.parent
    assert [
        history.audit[k]
        for k in ("days", "bars", "news", "zero", "single", "multiple", "mixed", "pending")
    ] == [1566, 18792, 23200, 10149, 5316, 3327, 2548, 2]
    assert history.bars.iloc[0].open == 2500 and history.bars.iloc[-1].close == 1736
    assert history.news.iloc[7].tradable_from_bar == history.bars.index[4]
    assert np.isclose(
        1e4 * (history.bars.close.iloc[4] / history.bars.open.iloc[4] - 1), -19.9560966
    )
    result = pilot(history)
    np.testing.assert_allclose(
        result["means"][:, 1], [-2.87, 3.36, -2.16, -7.83, -10.85, -3.54], atol=0.005
    )
    np.testing.assert_allclose(
        result["bounds"][1], [4.71, 13.28, 11.58, 5.85, 0.98, 1.08], atol=0.005
    )
    assert result["tied"]


def test_challenge_isolation_and_stale_rejection(tmp_path, monkeypatch):
    from harness.cli import verify_plan
    from harness.common import CONFIG, digest, release, versions

    monkeypatch.setattr("harness.data.ROUNDS", tmp_path / "rounds")
    base = load(PRACTICE, "round-a")
    other = load(PRACTICE, "round-b")
    assert base.root != other.root and base.root.parent.name == "round-a"

    mod_dir = tmp_path / "modified"
    mod_dir.mkdir()
    files = contents(PRACTICE)
    lines = files["prices_hourly.csv"].decode().splitlines()
    parts = lines[1].split(",")
    parts[-2] = str(int(parts[-2]) + 1)
    lines[1] = ",".join(parts)
    files["prices_hourly.csv"] = ("\n".join(lines) + "\n").encode()
    dlines = files["prices_daily.csv"].decode().splitlines()
    dparts = dlines[1].split(",")
    dparts[-1] = str(int(dparts[-1]) + 1)
    dlines[1] = ",".join(dparts)
    files["prices_daily.csv"] = ("\n".join(dlines) + "\n").encode()
    for name, raw in files.items():
        (mod_dir / name).write_bytes(raw)
    modified = load(mod_dir, "round-a")
    assert modified.root != base.root and modified.audit["hashes"] != base.audit["hashes"]

    plan = dict(
        challenge="round-a",
        data=base.audit["hashes"],
        code=release(),
        config=CONFIG,
        dependencies=versions(),
    )
    plan["id"] = digest(plan)
    verify_plan(plan, base, "round-a")
    with pytest.raises(ValueError, match="differ"):
        verify_plan(plan, other, "round-b")
    with pytest.raises(ValueError, match="differ"):
        verify_plan(plan, modified, "round-a")


def test_reject_bad_archive(tmp_path):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("../news.csv", "ignored")
    with pytest.raises(ValueError, match="Unsafe"):
        load(path)


def test_missing_or_duplicate_bar():
    files = contents(PRACTICE)
    del files["prices_daily.csv"]
    assert parse(files).audit["daily_derived"]
    lines = files["prices_hourly.csv"].splitlines()
    files["prices_hourly.csv"] = b"\n".join(lines[:10] + lines[11:])
    with pytest.raises(ValueError, match="Gaps"):
        parse(files)


def test_clock():
    assert next_bar("2020-12-18 19:00") == "2020-12-21 08:00"
    assert next_bar("2020-12-18 18:00") == "2020-12-18 19:00"
    e = dict(headline="event")
    assert len(merge_news([e], [e, e])) == 2


def test_account():
    book = PaperExchange()
    book.fill(1, 1, 2000)
    book.fill(2, -1, 2010)
    assert book.cash == pytest.approx(224.9375)
    assert book.trades == 1
    short_book = PaperExchange()
    short_book.fill(1, -1, 2010)
    short_book.fill(2, 1, 2000)
    assert short_book.cash == pytest.approx(224.9375)
    assert short_book.trades == 1 and short_book.fees == pytest.approx(25.0625)
    book.fill(3, -2, 2000)
    book.fill(3, 2, 2000)
    assert book.trades == 1
    assert capacity(1e6, 2500) == 16
    assert capacity(900_000, 2500) == 14
    assert capacity(50_000, 2000) == 1
    assert capacity(1e6, 1000) == 20
    assert optimise(0, 40, 2000, 1e6, 1, 1, 0.65, 2, 2) == 0


def test_round_trip():
    path = PaperExchange().run([2000] * 3, [2000] * 3, [1, 0, 0])
    assert path.equity[-1] == pytest.approx(999975)
    assert path.returns[0] < 0 and path.returns[1] < 0 and path.returns[2] == 0
    assert path.trades == 1 and path.fees == pytest.approx(25)
    short_path = PaperExchange().run([2000] * 3, [2000] * 3, [-1, 0, 0])
    assert short_path.equity[-1] == pytest.approx(999975)
    assert short_path.trades == 1 and short_path.fees == pytest.approx(25)
    path = PaperExchange().run([2000] * 5, [2000] * 5, [2, 3, 1, -3, -1])
    assert path.trades == 2 and path.turnover == 12 and path.fills[-1]["settlement"]
    assert path.fills[-1]["cost"] == 0
    partial = PaperExchange(rules=dict(PaperExchange().rules, capital=50_000)).run(
        [2000] * 3, [2000] * 3, [3, 0, 0]
    )
    assert partial.positions.max() == 0 and partial.rejected == 1


def test_constraints():
    book = PaperExchange()
    book.submit(0, 20, 1200)
    assert len(book.fills) == 4 and book.position == 20
    book.submit(1, -20, 1200)
    assert book.position == 20
    book.submit(2, -20, 1200)
    assert book.position == 0
    book.submit(4, -20, 1200)
    assert book.position == -20
    limiter = Pacer()
    assert [limiter.allow(0.01) for _ in range(5)] == [True] * 4 + [False]
    assert limiter.allow(0.02, True)
    assert not limiter.allow(0.03, True)
    assert limiter.allow(1.02)


def test_matrix():
    rng = np.random.default_rng(9)
    p = 2000 + np.cumsum(rng.normal(0, 1, 2041))
    q = rng.integers(-2, 3, (9, 2040))
    for targets_, path in zip(q, matrix_eval(p[:-1], p[1:], q), strict=True):
        assert path.backend == "matrix"
        compare(path, PaperExchange().run(p[:-1], p[1:], targets_))
    assert matrix_eval(p[:-1], p[1:], q * 9)[0].fallback
    assert matrix_eval(p[:-1], p[1:], q, unavailable=[4])[0].fallback
    assert matrix_eval(p[:-1], p[1:], q, dynamic=True)[0].fallback


def test_score():
    assert points(1.5, 12, -2, 3) == 70.30
    assert points(2.5, 4, -2, 3) == 45.05
    assert points(0, 4, 1, 1) == 25
    assert points(np.nan, 0, 1, 1) == 0
    assert points(51, 8, -10, 10) == 100
    assert points(-33, 8, -10, 10) == 1
    assert points(2.0, 4, 0, 4) == 25.25
    assert np.isnan(sharpe([0] * 200))
    assert np.isnan(sharpe([0.001] * 50))
    assert challenge_total([dict(points=i, return_pct=1) for i in range(14)]) == (88, 11)
    assert challenge_total([dict(points=10, return_pct=i) for i in range(14)]) == (
        110,
        sum(range(3, 14)),
    )


def test_statistical_controls():
    r = np.random.default_rng(7).normal(size=(2400, 3))
    info = effective_trials(np.c_[r, r[:, 1]])
    assert info["distinct"] == 3 and info["clusters"] == 3
    assert uncertainty(r[:, 1], 1, 0.01)["dsr"] >= uncertainty(r[:, 1], 50, 0.01)["dsr"]
    np.testing.assert_allclose(by_fdr([0.01, 0.02]), [0.03, 0.03])
    test = partitions(r)
    assert test["splits"] == 70 and len(test["cpcv_sharpes"]) == 28


def test_eligibility():
    assert targets("N1", [1] * 9).tolist() == [0, 1, 1, 1, 0, 1, 1, 1, 0]
    assert targets("N1", [1] * 5, lost=[1]).tolist() == [0, 0, 1, 1, 1]
    assert targets("C1", [1] * 5, lag=1).sum() == 0


def test_future_invariance():
    prefix_test()


def test_all_signals():
    from harness.common import RESEARCH
    from harness.replay import StreamEngine, tape, warm
    from harness.sim import SCENARIOS, outage
    from harness.validate import score_block, simulate

    h = synthetic(days=290)
    table = build(h)
    model = fit(table.iloc[:1440], h.bars.iloc[:1440])
    assert any(abs(c) > 0 for q in model["quantiles"] for c in q[1:])
    paths, latency = replay_block(h, 1440, model, list(RULES), table)
    assert all(len(p.returns) == 2040 for p in paths.values()) and latency >= 0
    assert paths["X4"].trades > 0

    first, initial, events = tape(h, 1440)
    stream = StreamEngine(warm(h, 1440), model, RESEARCH["sprint"], first, initial)
    streamed = {name: [0] for name in RESEARCH["sprint"]}
    for msg in events:
        out = stream.tick(msg)
        if out is not None:
            for name, v in out.items():
                streamed[name].append(v)

    sub = h.bars.iloc[1440:3480]
    sig = score_block(table, 1440, model)
    for name in RESEARCH["sprint"]:
        np.testing.assert_array_equal(streamed[name], targets(name, sig[name]))
        for scenario, (fee, lag) in SCENARIOS.items():
            lost = outage(2040, 42) if scenario == "outage" else []
            desired = targets(name, sig[name], lag=lag, lost=lost)
            res = simulate(sub, desired, fee, lost, exact=True)
            assert len(res.returns) == 2040
            if name == "C1" and lag:
                assert res.trades == 0


def test_synthetic_discovery_and_null_fdr():
    from harness.scan import study
    from harness.selftest import selftest

    pos = synthetic(seed=7, days=200, effect="news")
    _, pos_table, _, _ = study(pos, seed=7)
    strong_pos = pos_table[(pos_table.group == "3 / positive") & (pos_table.horizon == 1)]
    strong_neg = pos_table[(pos_table.group == "3 / negative") & (pos_table.horizon == 1)]
    assert float(strong_pos.q_by.iloc[0]) < 0.05 and float(strong_pos.mean_bp.iloc[0]) > 25
    assert float(strong_neg.q_by.iloc[0]) < 0.05 and float(strong_neg.mean_bp.iloc[0]) < -25

    null = synthetic(seed=7, days=200, effect="null")
    _, null_table, _, _ = study(null, seed=7)
    assert int((null_table.q_by < 0.05).sum()) == 0

    report = selftest(42)
    assert report["rates"] == {"news": 1.0, "calendar": 1.0, "flip": 0.0, "null": 0.0}


def test_bootstrap_excludes_flat_replicates():
    from harness.inference import paired

    rng = np.random.default_rng(42)
    panel = rng.normal(size=(600, 3))
    panel[:, 0] = 0
    panel[60:, 1] = 0
    result = paired(panel, days=5, draws=200, seed=42)
    assert result["valid_draws"][0] == 0
    assert 0 < result["valid_draws"][1] < 200
    assert np.isnan(result["pointwise"][0]).all()
    assert np.isfinite(result["pointwise"][1]).all()


def test_suffix_mutation_selection_invariance():
    from harness.strategy import columns, scores

    base = synthetic(days=290, effect="news")
    mutated = synthetic(days=290, effect="news")
    cut = 1800
    mutated.bars.loc[mutated.bars.index[cut] :, "close"] *= 0.83
    mutated.news.loc[mutated.news.tradable_from_bar >= mutated.bars.index[cut], "strength"] = 0.05

    t1, t2 = build(base), build(mutated)
    m1 = fit(t1.iloc[:1440], base.bars.iloc[:1440], full=True)
    m2 = fit(t2.iloc[:1440], mutated.bars.iloc[:1440], full=True)
    assert m1 == m2
    s1 = scores(columns(t1.iloc[:cut]), m1)
    s2 = scores(columns(t2.iloc[:cut]), m2)
    for name in RULES:
        np.testing.assert_array_equal(targets(name, s1[name]), targets(name, s2[name]))
