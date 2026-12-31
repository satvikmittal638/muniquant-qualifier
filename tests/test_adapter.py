import pytest

from harness.bot import Writer, preflight
from harness.client import official
from harness.common import MARKET, ROOT, read, write
from harness.features import build
from harness.mock_ws import rehearse
from harness.selftest import synthetic
from harness.strategy import fit


class Stub:
    def __init__(self, code=None):
        self.code = code
        self.calls = []
        self.position = 0
        self.external = 0

    def account(self):
        return dict(
            position=self.position + self.external,
            bot=dict(position=self.position, active=True),
            open_orders=[],
            equity=1e6,
            risk=dict(room_buy=10, room_sell=10),
        )

    def order(self, side, qty, request_id):
        self.calls.append(request_id)
        if self.code in (401, 403, 422, 429, 409):
            error = {422: official.Rejected, 429: official.RateLimited}.get(
                self.code, official.APIError
            )
            raise error(self.code, "synthetic refusal", retry_after=0.5)
        if self.code != 504:
            self.position += qty if side == "buy" else -qty
        if self.code in (408, 504):
            raise official.ServerUnavailable(0, "lost reply")
        return dict(filled=qty, resting=0)


def tick(**overrides):
    return dict(dict(step=3, state="running", mid=2000), **overrides)


@pytest.mark.parametrize("code", [401, 403, 409, 422, 429, 408, 504, None])
def test_outcomes(code):
    client = Stub(code)
    log = []
    w = Writer(client, log.append, True, MARKET, client.account())
    for _ in range(2):
        w.route(tick(), 1, lambda: True)
    assert len(client.calls) == 1
    if code in (401, 403, 409):
        assert w.state == "HALTED"
    if code == 504:
        assert w.state == "RECONCILING"
    if code in (408, None):
        assert w.position == 1
    assert log[1]["kind"] == "intent"


def test_safety():
    client = Stub()
    w = Writer(client, lambda _: None, False, MARKET, client.account())
    w.route(tick(), 1, lambda: True)
    w.enabled = True
    w.route(tick(), 1, lambda: False)
    for msg in (tick(recovered=True), tick(finished=True), tick(state="paused")):
        w.route(msg, 1, lambda: True)
    client.external = 1
    w.route(tick(), 1, lambda: True)
    assert w.state == "HALTED" and not client.calls


def test_preflight():
    market = read(ROOT / "api-guide/raw/market.json")
    account = Stub().account()
    team = dict(active="practice")
    preflight(team, market, account, "practice", market["qualifier"]["next_bar"])
    market["step"] = 0
    with pytest.raises(ValueError):
        preflight(team, market, account, "practice", market["qualifier"]["next_bar"])


def test_mock_offline(tmp_path):
    h = synthetic(days=460)
    write(tmp_path / "plan.json", dict(train_end=3480, id="p1", seed=42))
    table = build(h)
    write(
        tmp_path / "fold_plans/1440.json",
        fit(table.iloc[:1440], h.bars.iloc[:1440], False),
    )
    clean = rehearse(h, tmp_path, faulted=False)
    assert (
        clean["steps"] == 2040
        and clean["parity"]
        and clean["duplicate"] == 0
        and clean["recovered"] == 0
    )
    result = rehearse(h, tmp_path, faulted=True)
    assert result["recovered"] == 6 and result["parity"] and result["duplicate"] == 1
    assert set(result["faults"].values()) == {408, 422, 429}


def test_seed_contract(monkeypatch):
    from harness.cli import arguments

    monkeypatch.setattr(
        "sys.argv",
        [
            "mq",
            "mock-ws",
            "--challenge",
            "practice",
            "--run",
            "latest",
            "--faults",
            "all",
            "--seed",
            "42",
        ],
    )
    assert arguments().seed == 42


def test_readiness_rejects_stale_evidence(tmp_path):
    from harness.replay import readiness

    write(tmp_path / "plan.json", dict(id="new", rule="N1", code="current"))
    write(tmp_path / "audit.json", dict(client_matches=True))
    write(tmp_path / "selftest.json", dict(prefix=True, code="current"))
    for name in ["verification", "mock_clean", "mock_faults"]:
        write(tmp_path / f"{name}.json", dict(parity=True, plan="new"))
    assert readiness(tmp_path)["offline_gates_passed"]
    write(tmp_path / "mock_faults.json", dict(parity=True, plan="old"))
    assert not readiness(tmp_path)["offline_gates_passed"]


def test_failed_rehearsal_clears_previous_gate(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from harness import cli, data, mock_ws
    from harness.common import CONFIG, digest, release, versions
    from harness.replay import readiness

    plan = dict(
        code=release(),
        challenge="practice",
        data={},
        config=CONFIG,
        dependencies=versions(),
        seed=42,
        rule="N1",
    )
    plan["id"] = digest(plan)
    write(tmp_path / "plan.json", plan)
    write(tmp_path / "selftest.json", dict(prefix=True, code=plan["code"]))
    write(tmp_path / "audit.json", dict(client_matches=True))
    for name in ("verification", "mock_clean", "mock_faults"):
        write(tmp_path / f"{name}.json", dict(parity=True, plan=plan["id"]))
    assert readiness(tmp_path)["offline_gates_passed"]

    def fail(*args):
        raise RuntimeError("mock failed")

    args = SimpleNamespace(
        command="mock-ws", challenge="practice", run="test", seed=42, faults="all"
    )
    monkeypatch.setattr(cli, "arguments", lambda: args)
    monkeypatch.setattr(cli, "resolve", lambda *_: tmp_path)
    monkeypatch.setattr(data, "load", lambda _: SimpleNamespace(audit={"hashes": {}}))
    monkeypatch.setattr(mock_ws, "rehearse", fail)
    with pytest.raises(RuntimeError, match="mock failed"):
        cli.main()
    assert not read(tmp_path / "verification.json")["offline_gates_passed"]


def test_reconciliation(tmp_path):
    import json

    from harness.postmortem import reconcile
    from harness.replay import tape

    history = synthetic(days=300)
    start = 130 * 12
    past = history.prefix(start)
    model = fit(build(past), past.bars, False)
    write(tmp_path / "plan.json", dict(model=model, rule="flat"))
    _, initial, ticks = tape(history, start)
    events = [dict(kind="feed", message=dict(type="snapshot", news=initial))]
    for msg in ticks:
        events.append(dict(kind="feed", message=msg))
        events.append(dict(kind="decision", step=msg["step"], target=0, position=0))
    journal = tmp_path / "events.jsonl"
    write(journal, "".join(json.dumps(e, default=str) + "\n" for e in events))
    result = reconcile(past, tmp_path)
    assert not result["missing"] and "first_divergence" not in result
    assert result["ideal"] == result["confirmed_only"]
    assert result["received"] == result["ideal"]
    assert len((tmp_path / "reconciliation.csv").read_text().splitlines()) == 2041
    events.extend(
        [
            dict(kind="intent", step=1, side="buy", request_id="entry"),
            dict(
                kind="fill",
                request_id="entry",
                step=1,
                response=dict(fills=[dict(qty=1, price=2000)]),
            ),
            dict(kind="flatten_requested", step=2),
            dict(kind="flatten_result", step=2, response=dict(fills=[dict(qty=1, price=2010)])),
        ]
    )
    write(journal, "".join(json.dumps(e, default=str) + "\n" for e in events))
    result = reconcile(past, tmp_path)
    assert not result["unresolved_closes"]
    assert result["confirmed_only"]["equity"] == 1000250
    assert result["confirmed_only"]["trades"] == 1
    write(journal, json.dumps(dict(kind="intent", request_id="unanswered")) + "\n")
    result = reconcile(past, tmp_path)
    assert len(result["missing"]) == 2040 and result["unknown"] == ["unanswered"]


def test_cli_observer_startup_with_read_only_input(tmp_path, monkeypatch):
    """Replace every connector before invoking the entry point."""
    from contextlib import nullcontext

    from harness import bot, cli, data
    from harness.common import CONFIG, digest, release, versions

    history = synthetic(days=2)
    history.audit.update(client_matches=True, hashes={})
    assert history.root is None
    root = tmp_path / "practice" / "fixture"
    folder = root / "runs" / "test"
    plan = dict(
        code=release(),
        challenge="practice",
        data={},
        config=CONFIG,
        dependencies=versions(),
        rule="flat",
    )
    plan["id"] = digest(plan)
    write(folder / "manifest.json", dict(status="complete"))
    write(folder / "plan.json", plan)
    sessions = []

    def capture(client, source, frozen, target, enabled):
        assert not enabled and source is history
        assert target.parent == root / "sessions"
        assert read(target / "plan.json") == frozen == plan
        sessions.append(target)

    monkeypatch.setattr(bot, "ROUNDS", tmp_path)
    monkeypatch.setattr(cli, "ROUNDS", tmp_path)
    monkeypatch.setattr(bot, "session", capture)
    monkeypatch.setattr(data, "load", lambda _: history)
    monkeypatch.setattr(official, "Client", lambda *_args, **_kwargs: nullcontext(Stub()))
    monkeypatch.setenv("MQ_KEY", "offline")
    args = ["mq", "observe", "--challenge", "practice", "--plan", str(folder / "plan.json")]
    monkeypatch.setattr("sys.argv", args)
    cli.main()
    assert len(sessions) == 1
    monkeypatch.setattr("sys.argv", ["mq", "live", *args[2:], "--enable-orders"])
    with pytest.raises(ValueError, match="No executable"):
        cli.main()
    assert len(sessions) == 1


def test_shared_account_controls_are_respected():
    client = Stub()
    market = read(ROOT / "api-guide/raw/market.json")
    for attr in ("take_profit", "stop", "risk_locked"):
        account = client.account()
        account[attr] = True
        with pytest.raises(ValueError, match="already in use"):
            preflight(
                dict(active="practice"),
                market,
                account,
                "practice",
                market["qualifier"]["next_bar"],
            )
    w = Writer(client, lambda _: None, True, MARKET, client.account())
    w.transition("HALTED", "unconfirmed close")
    w.transition("READY", "market resumed")
    w.route(tick(), 1, lambda: True)
    assert w.state == "HALTED" and not client.calls


def test_observer_zero_orders_and_controls(tmp_path):
    import json
    import time

    import httpx

    from harness.bot import session
    from harness.clock import next_bar, stamp
    from harness.mock_ws import MockMarket
    from harness.replay import StreamEngine, tape, warm

    h = synthetic(days=180)
    table = build(h)
    model = fit(table.iloc[:-24], h.bars.iloc[:-24], False)
    prefix = h.prefix(len(h.bars) - 24)
    first = next_bar(stamp(prefix.bars.index[-1]))
    _, initial, ticks = tape(h, len(prefix.bars))
    # Keep a minimal clean 24-bar tail for fast observer session check.
    tail = [
        dict(t, step=i, seq=i * 2 + 3, ts=time.time(), finished=(i == len(ticks[:24]) - 1))
        for i, t in enumerate(ticks[:24])
    ]
    market = MockMarket(initial, tail, faulted=False)
    market_info = read(ROOT / "api-guide/raw/market.json")
    market_info["total_steps"] = 2040
    market_info["ts"] = time.time()
    market_info["qualifier"] = dict(bar=stamp(prefix.bars.index[-1]), next_bar=first)

    def observer_http(request):
        if request.url.path == "/team":
            return httpx.Response(200, json={"active": "practice", "challenges": []})
        if request.url.path == "/market":
            return httpx.Response(200, json=market_info)
        if request.url.path == "/account":
            return httpx.Response(
                200,
                json=dict(
                    position=0,
                    bot=dict(position=0, active=True),
                    open_orders=[],
                    equity=1e6,
                    risk=dict(room_buy=20, room_sell=20),
                ),
            )
        if request.url.path == "/orders":
            raise AssertionError("Observer must not place orders")
        return market.http(request)

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    plan = dict(id="obs", challenge="practice", rule="N1", model=model)
    with httpx.Client(
        transport=httpx.MockTransport(observer_http), base_url="http://localhost"
    ) as http:
        client = official.Client(
            "http://localhost", "offline", http=http, connect=market.connect, retries=0
        )
        session(client, prefix, plan, session_dir, enabled=False)
    events = [json.loads(line) for line in (session_dir / "events.jsonl").read_text().splitlines()]
    assert not any(e["kind"] == "intent" for e in events)
    assert (session_dir / "result.json").exists() and (session_dir / "checkpoint.json").exists()

    # PAUSE and FLATTEN controls plus sequence/clock drift checks on Writer and StreamEngine.
    client = Stub()

    def close_position():
        client.position = 0
        return dict(position=0)

    client.close_position = close_position
    log = []
    now = [10.0]
    w = Writer(client, log.append, True, MARKET, client.account(), clock=lambda: now[0])
    w.route(tick(), 1, lambda: True)
    assert w.position == 1
    w.transition("PAUSED", "operator pause")
    w.route(tick(step=4), -1, lambda: True)
    assert w.position == 1 and len(client.calls) == 1
    w.transition("RUNNING", "resumed")
    now[0] += 1.0
    w.flatten(5)
    assert w.state == "PAUSED" and w.position == 0

    eng = StreamEngine(warm(prefix, len(prefix.bars)), model, ["N1"], first, initial)
    with pytest.raises(ValueError, match="sequence"):
        eng.tick(dict(tail[1], step=2))
