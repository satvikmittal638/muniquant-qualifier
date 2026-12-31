"""Offline socket-pair server. Uses the production dispatcher with synthetic credentials."""

import time

import httpx
import numpy as np

from harness.client import official
from harness.common import write
from harness.mock_ws import MockMarket
from harness.sim import PaperExchange, compare

from .my_bot import RULE, run, seed, validate, version
from .research import CUT, OUT, candidates, data, features
from .verify import inputs


def check(b, n, desired, fault, enabled):
    first, initial, warn, ticks = inputs(b, n, CUT)
    m = MockMarket(initial, ticks, fault)
    missed = []
    logs = []

    class Sim(official.Client):
        def stream(self, **kwargs):
            for msg in super().stream(**kwargs):
                if msg["type"] == "tick":
                    m.index = msg["step"] + 1
                    m.book.mark(msg["mid"])
                    if msg.get("recovered"):
                        missed.append(m.index)
                yield dict(msg, ts=time.time())

    with httpx.Client(transport=httpx.MockTransport(m.http), base_url="http://localhost") as http:
        c = Sim("http://localhost", "offline", http=http, connect=m.connect, retries=0, backoff=0)
        run(c, first, initial, warn, c.account(), enabled, logs.append, clock=lambda: m.index * 0.5)
    for thread in m.threads:
        thread.join(2)
    assert not m.problems and m.index == 2040
    assert [e["message"]["step"] for e in logs if e["kind"] == "tick"] == list(range(2040))
    recorded = [0] + [
        e["target"] for e in logs if e["kind"] in ("decision", "recovered", "skipped")
    ]
    np.testing.assert_array_equal(desired, recorded)
    if not enabled:
        desired = np.zeros_like(desired)
        assert not m.ids and not m.faults
    if fault:
        assert len(missed) == 6 and m.duplicate == 1 and set(m.faults.values()) == {408, 422, 429}
        assert sum(e["kind"] == "reconciled" for e in logs) == 1
    bars = b.iloc[CUT:]
    sim = m.book.finish(bars.close.iat[-1])
    expected = PaperExchange().run(
        bars.open.values, bars.close.values, desired, unavailable=missed, faults=m.faults
    )
    compare(sim, expected)
    return dict(
        orders=len(m.ids),
        refused=sim.rejected,
        recovered=len(missed),
        trades=sim.trades,
        net=sim.equity[-1] - 1e6,
    )


def main():
    validate()
    b, n = data(True)
    q = candidates(features(b, n))[RULE][CUT:].copy()
    q[0] = 0
    tests = {
        label: check(b, n, q, fault, enable)
        for label, fault, enable in [
            ("clean", False, True),
            ("fault", True, True),
            ("observer", False, False),
        ]
    }
    pending, warn = seed()
    print(tests)
    write(
        OUT / "mock.json",
        dict(
            version=version(), passed=True, tests=tests, pending=len(pending), initial_warning=warn
        ),
    )


if __name__ == "__main__":
    main()
