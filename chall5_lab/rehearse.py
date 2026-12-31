"""Check signal parity and execution over local socket pairs and in-memory HTTP."""

import time
from types import SimpleNamespace

import httpx
import numpy as np

from harness.client import official
from harness.common import write
from harness.mock_ws import MockMarket
from harness.replay import tape
from harness.sim import PaperExchange, compare

from .data import DAYS, SPLIT, load
from .diagnostics import inventory
from .extensions import priority
from .extensions.paths import inputs
from .extensions.search import candidates, context
from .my_bot import MODES, PROOF, match_history, run, target, validate, version
from .policy import Policy, opening
from .research import plans


def test_rule():
    bar = "2026-12-22 08:00"
    event = dict(
        tradable_from_bar=bar,
        window="after_close",
        category="INVENTORIES",
        sentiment="positive",
        strength=0.7,
    )
    assert opening([event, event], bar) == 1
    assert opening([event, dict(event, strength=0.699)], bar) == 0
    assert opening([dict(event, sentiment="negative", strength=0.6)], bar) == -1
    assert opening([dict(event, sentiment="negative", strength=0.599)], bar) == 0
    assert opening([event, {}], bar) == 0 and opening([], bar) == 0
    assert opening([event, event], bar.replace("08:", "09:")) == 0
    p = Policy("2026-12-21 19:00")
    msg = dict(step=0, news=[event, event])
    assert p.tick(msg) == 1 and p.tick(msg) is None and p.tick({"step": 1}) == 0
    try:
        p.tick({"step": 3})
    except ValueError:
        pass
    else:
        raise AssertionError("Gap not detected")


def test_history_guard():
    from .data import SRC

    def reply(request):
        assert request.url.params["challenge"] == "offline"
        data = (SRC / request.url.path.split("/")[-1]).read_bytes()
        return httpx.Response(200, content=data)

    with httpx.Client(transport=httpx.MockTransport(reply), base_url="http://localhost") as h:
        match_history(h, "offline")
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"other")),
        base_url="http://localhost",
    ) as h:
        try:
            match_history(h, "offline")
        except RuntimeError:
            pass
        else:
            raise AssertionError("Wrong challenge accepted")


def check(b, items, desired, mode, fault, enabled, stale=False):
    first, initial, ticks = items
    m = MockMarket(initial, ticks, fault)
    missed = []
    logs = []
    late = set()
    if stale:
        entries = (
            np.flatnonzero(abs(desired) == priority.LIMIT)
            if mode == priority.NAME
            else np.flatnonzero(desired)
        )
        # Lose an entry, then miss a different exit. Do not enter one bar late.
        late = {int(entries[0]), int(entries[1]) + 1}

    class Sim(official.Client):
        def stream(self, **kwargs):
            for msg in super().stream(**kwargs):
                if msg["type"] == "tick":
                    m.index = msg["step"] + 1
                    m.book.mark(msg["mid"])
                    if msg.get("recovered"):
                        missed.append(m.index)
                age = 1.0 if msg["type"] == "tick" and m.index in late else 0.0
                yield dict(msg, ts=time.time() - age)

    with httpx.Client(transport=httpx.MockTransport(m.http), base_url="http://localhost") as http:
        c = Sim("http://localhost", "offline", http=http, connect=m.connect, retries=0, backoff=0)
        run(
            c,
            first,
            c.account(),
            enabled,
            logs.append,
            mode,
            clock=lambda: m.index * 0.5,
            closes=b.close.values[-2101:-2040],
        )
    for thread in m.threads:
        thread.join(2)
    assert not m.problems and m.index == 2040
    assert [e["message"]["step"] for e in logs if e["kind"] == "tick"] == list(range(2040))
    recorded = [0] + [
        e["target"] for e in logs if e["kind"] in ("decision", "recovered", "skipped")
    ]
    np.testing.assert_array_equal(desired, recorded)
    assert {e["step"] + 1 for e in logs if e["kind"] == "skipped"} == late
    if not enabled:
        desired = np.zeros_like(desired)
        assert not m.ids and not m.faults
    if fault:
        assert len(missed) == 6 and m.duplicate == 1 and set(m.faults.values()) == {408, 422, 429}
        assert sum(e["kind"] == "reconciled" for e in logs) == 1
        assert not set(missed).intersection([e["step"] + 1 for e in logs if e["kind"] == "intent"])
    bars = b.iloc[-2040:]
    sim = m.book.finish(bars.close.iat[-1])
    expected = PaperExchange().run(
        bars.open.values,
        bars.close.values,
        desired,
        unavailable=set(missed) | late,
        faults=m.faults,
    )
    compare(sim, expected)
    return dict(
        orders=len(m.ids),
        refused=sim.rejected,
        recovered=len(missed),
        stale=len(late),
        trades=sim.trades,
        net=sim.equity[-1] - 1e6,
    )


def main():
    test_rule()
    test_history_guard()
    b, n, _, a = load(DAYS)
    ctx = context(inputs())
    np.testing.assert_array_equal(priority.history(), b.close.values[-61:])
    n = n.drop(columns="k")
    expected = {"pair_high": plans(b, n, a)["pair_high"], "inventory_only": inventory(n, a)}
    report = {mode: dict(bars=0) for mode in MODES}
    for start in range(36, DAYS, 170):
        event = n[n.tradable_from_bar.between(b.index[start * 12], b.index[(start + 170) * 12 - 1])]
        items = tape(SimpleNamespace(bars=b, news=event), start * 12)
        for mode in MODES:
            if mode == priority.NAME:
                policy = priority.Priority(
                    items[0], b.close.values[start * 12 - 61 : start * 12], items[1]
                )
            else:
                policy = Policy(items[0])
            recorded = [0]
            for tick in items[2]:
                v = target(policy, tick, mode)
                if v is not None:
                    recorded.append(v)
            if mode == priority.NAME:
                desired = candidates(ctx, start * 12, (start + 170) * 12)[mode]
            else:
                desired = expected[mode][start * 12 : (start + 170) * 12].copy()
            desired[0] = 0
            np.testing.assert_array_equal(recorded, desired)
            report[mode]["bars"] += len(recorded)
            if start == SPLIT:
                report[mode]["stale"] = check(b, items, desired, mode, False, True, stale=True)
                for label, fault, enabled in [
                    ("clean", False, True),
                    ("fault", True, True),
                    ("observer", False, False),
                ]:
                    report[mode][label] = check(b, items, desired, mode, fault, enabled)
    write(PROOF, dict(report, version=version()))
    for mode in MODES:
        validate(mode)
    print(report)


if __name__ == "__main__":
    main()
