"""Exercise the frozen policy against a socket-pair feed and in-process exchange."""

import contextlib
import io
import json
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from harness.client import official
from harness.clock import stamp
from harness.common import ROOT, read, write
from harness.mock_ws import MockMarket
from harness.replay import tape
from harness.sim import PaperExchange, compare

from .adaptive_check import candidates
from .live import OUT, Dispatcher, checked_plan, readiness_id, session
from .settlement import reconcile


def check(h, plan, faulted, enabled):
    start = len(h.bars) - 2040
    past = h.prefix(start)
    bars = h.bars.iloc[start:]
    first, events, ticks = tape(h, start)
    market = MockMarket(events, ticks, faulted)
    profile = read(ROOT / "api-guide/raw/market.json")
    profile["qualifier"] = dict(bar=stamp(past.bars.index[-1]), next_bar=first)
    target = candidates(h)[plan["rule"]][-2040:].copy()
    target[0] = 0
    if not enabled:
        target[:] = 0
    missing = []

    def handle(request):
        if request.url.path == "/market":
            return httpx.Response(200, json=dict(profile, ts=time.time()))
        if request.url.path == "/account":
            account = market.http(request).json()
            account.update(
                open_orders=[], trades=len(market.book.fills), completed_trades=market.book.trades
            )
            return httpx.Response(200, json=account)
        if not enabled and request.method != "GET":
            raise AssertionError("Observer attempted to write")
        return market.http(request)

    class Simulated(official.Client):
        def stream(self, **options):
            for msg in super().stream(**options):
                if msg["type"] == "tick":
                    market.index = msg["step"] + 1
                    market.book.mark(msg["mid"])
                    if msg.get("recovered"):
                        missing.append(market.index)
                yield dict(msg, ts=time.time())

    original = Dispatcher.__init__

    def init(self, *args, **kwargs):
        original(self, *args, clock=lambda: market.index * 0.5, **kwargs)

    from unittest.mock import patch

    with (
        httpx.Client(transport=httpx.MockTransport(handle), base_url="http://localhost") as http,
        tempfile.TemporaryDirectory(dir=OUT, prefix="mock-") as tmp,
        patch.object(Dispatcher, "__init__", init),
        patch("challenges.challenge_03.bot.live.FIRST", first),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        client = Simulated(
            "http://localhost", "offline", http=http, connect=market.connect, retries=0, backoff=0
        )
        session(
            client, dict(active=plan.get("challenge", "2026-12-18")), past, plan, Path(tmp), enabled
        )
        logs = [json.loads(s) for s in (Path(tmp) / "events.jsonl").read_text().splitlines()]
        if enabled and not faulted:
            write(Path(tmp) / "selection.json", plan)
            with patch("challenges.challenge_03.bot.settlement.checked_plan", return_value=(past, plan)):
                audit = reconcile(Path(tmp))
            assert not audit["missing"] and not audit["target_mismatches"]
            assert audit["different_lot_bars"] == 0
        if not enabled:
            assert not any(e["kind"] == "intent" for e in logs)
        if faulted:
            assert (
                len(missing) == 6
                and market.duplicate == 1
                and set(market.faults.values()) == {408, 422, 429}
            )
            assert sum(e["kind"] == "reconciled" for e in logs) == 1
    for thread in market.threads:
        thread.join(2)
    assert not market.problems
    actual = market.book.finish(ticks[-1]["mid"])
    expected = PaperExchange().run(
        bars.open.values, bars.close.values, target, missing, market.faults
    )
    compare(expected, actual)
    if enabled and not faulted:
        rows = pd.read_csv(OUT / "adaptive_folds.csv")
        pnl = rows.loc[
            (rows.rule == plan["rule"]) & (rows.fold == 8) & (rows.scenario == "base"), "pnl"
        ].item()
        np.testing.assert_allclose(actual.equity[-1] - actual.equity[0], pnl, atol=0.01, rtol=0)
    return dict(
        fills=actual.fill_count,
        trades=actual.trades,
        equity=actual.equity[-1],
        recovered=len(missing),
        duplicate=market.duplicate,
        steps=len(actual.returns),
        faults=market.faults,
    )


def main():
    write(OUT / "mock.json", dict(passed=False, id=readiness_id()))
    h, plan = checked_plan()
    tests = {}
    for name, fail, enable in [
        ("clean", False, True),
        ("faulted", True, True),
        ("observer", False, False),
    ]:
        tests[name] = check(h, plan, fail, enable)
        print(name, tests[name], flush=True)
    write(OUT / "mock.json", dict(id=readiness_id(), passed=True, tests=tests))


if __name__ == "__main__":
    main()
