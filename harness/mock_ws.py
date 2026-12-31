"""Accelerated offline qualifier. WebSocket over a socket pair, mock HTTP in process."""

import json
import socket
from http import HTTPStatus
from threading import Thread

import httpx
import numpy as np
from websockets.server import ServerProtocol
from websockets.sync.client import unix_connect
from websockets.sync.server import ServerConnection

from .bot import Writer
from .client import official
from .common import BARS, MARKET, read, write
from .features import build
from .replay import StreamEngine, tape, warm
from .sim import PaperExchange, compare
from .strategy import targets
from .validate import score_block


class MockMarket:
    def __init__(self, initial, ticks, faulted):
        self.initial = initial
        self.ticks = ticks
        self.faulted = faulted
        self.threads = []
        self.book = PaperExchange()
        self.index = 0
        self.faults = {}
        self.ids = {}
        self.recovered = 0
        self.duplicate = 0
        self.problems = []

    def serve(self, sock, resume):
        # A connected local socket pair avoids opening any network listener.
        ws = ServerConnection(sock, ServerProtocol(), ping_interval=None)
        try:
            ws.handshake()
            if json.loads(ws.recv()) != {"type": "auth", "key": "offline"}:
                raise AssertionError("Invalid mock authentication")

            def send(message):
                ws.send(json.dumps(message))

            send(dict(type="auth", ok=True, name="offline"))
            if resume:
                send(
                    dict(
                        type="hello",
                        seq=self.ticks[505]["seq"],
                        round="offline",
                        state="running",
                    )
                )
            else:
                send(
                    dict(
                        type="snapshot",
                        seq=1,
                        step=-1,
                        state="ready",
                        round="offline",
                        news=self.initial,
                    )
                )
            for tick in self.ticks[506 if resume else 0 :]:
                if self.faulted and not resume and tick["step"] == 500:
                    ws.close(1012, "mock restart")
                    return
                send(tick)
                if self.faulted and tick["step"] == 20:
                    send(tick)
                    self.duplicate += 1
            send(
                dict(
                    type="finished",
                    round="offline",
                    seq=self.ticks[-1]["seq"],
                    season_done=True,
                )
            )
            ws.close()
        except Exception as e:  # noqa: BLE001 - forward thread failures to the test runner
            self.problems.append(str(e))
        finally:
            sock.close()

    def connect(self, path):
        if len(self.threads) >= 2:
            raise RuntimeError(f"Unexpected mock reconnect {self.problems}")
        left, right = socket.socketpair()
        thread = Thread(target=self.serve, args=(right, "since=" in path), daemon=True)
        self.threads.append(thread)
        thread.start()
        return unix_connect(
            uri="ws://localhost/ws/market", sock=left, proxy=None, ping_interval=None
        )

    def http(self, request):
        if request.headers.get("X-API-Key") != "offline":
            return httpx.Response(401, json={})
        if request.url.path == "/season":
            return httpx.Response(200, json={"enabled": False})
        if request.url.path == "/ticks":
            since = int(request.url.params["since"])
            ticks = [
                {
                    k: v
                    for k, v in t.items()
                    if k in ("seq", "step", "day", "mid", "volume", "news")
                }
                for t in self.ticks[:506]
                if t["seq"] > since
            ]
            self.recovered += len(ticks)
            return httpx.Response(
                200,
                json=dict(
                    ticks=ticks, round="offline", reset=False, seq=ticks[-1]["seq"]
                ),
            )
        if request.url.path == "/account":
            return httpx.Response(
                200,
                json=dict(
                    position=self.book.position,
                    bot=dict(position=self.book.position),
                    equity=self.book.marks[-1],
                    risk=dict(room_buy=20, room_sell=20),
                ),
            )
        if request.url.path != "/orders":
            raise AssertionError(request.url)
        order = json.loads(request.content)
        key = order["request_id"]
        if key in self.ids:
            return httpx.Response(200, json=self.ids[key])
        qty = order["qty"] * (1 if order["side"] == "buy" else -1)
        fault = None
        if self.faulted and len(self.faults) < 3:
            fault = (429, 422, 408)[len(self.faults)]
            self.faults[self.index] = fault
        if fault in (422, 429):
            self.book.rejected += 1
            return httpx.Response(
                fault,
                json={"detail": HTTPStatus(fault).phrase},
                headers={"Retry-After": "0.1"},
            )
        self.book.fill(self.index, qty, self.ticks[self.index - 1]["mid"])
        self.ids[key] = dict(
            order_id=self.index, filled=abs(qty), resting=0, fills=[self.book.fills[-1]]
        )
        if fault == 408:
            raise httpx.ReadTimeout("Simulated lost acknowledgement")
        return httpx.Response(200, json=self.ids[key])


def rehearse(history, folder, faulted=True):
    # Use a development block and an active probe even if deployment is flat.
    plan = read(folder / "plan.json")
    start = plan["train_end"] - BARS
    model = read(folder / "fold_plans" / f"{start}.json")
    first, initial, ticks = tape(history, start)
    block = score_block(build(history), start, model)
    name = max(
        ["N1", "X1", "P1", "C1", "continue"], key=lambda k: np.count_nonzero(block[k])
    )
    market = MockMarket(initial, ticks, faulted)
    engine = StreamEngine(warm(history, start), model, [name], first, initial)
    seen = []
    lost = []
    desired = [0]
    with httpx.Client(
        transport=httpx.MockTransport(market.http), base_url="http://localhost"
    ) as http:
        client = official.Client(
            "http://localhost",
            "offline",
            http=http,
            connect=market.connect,
            retries=0,
            backoff=0,
        )
        journal = []
        writer = Writer(
            client,
            journal.append,
            True,
            MARKET,
            client.account(),
            clock=lambda: market.index * 0.5,
        )
        for msg in client.stream(until_done=True, max_reconnects=2):
            if msg["type"] != "tick":
                continue
            i = msg["step"]
            seen.append(i)
            market.book.mark(msg["mid"])
            result = engine.tick(msg)
            if result is None:
                continue
            market.index = i + 1
            desired.append(result[name])
            if msg.get("recovered"):
                lost.append(i + 1)
                continue
            writer.route(msg, result[name], lambda: client.feed_account == "offline")
            if writer.position != market.book.position:
                raise AssertionError("Unreconciled positions")
    for thread in market.threads:
        thread.join(2)
    if seen != list(range(BARS)) or market.problems:
        raise AssertionError((len(seen), market.problems))
    if faulted and (
        market.recovered != 6 or set(market.faults.values()) != {408, 422, 429}
    ):
        raise AssertionError("Fault schedule did not run")
    bars = history.bars.iloc[start : start + BARS]
    observed = market.book.finish(ticks[-1]["mid"])
    scheduled = targets(name, block[name], lost=lost)
    np.testing.assert_array_equal(scheduled, desired)
    reference = PaperExchange().run(
        bars.open.values, bars.close.values, scheduled, lost, market.faults
    )
    compare(observed, reference)
    result = dict(
        plan=plan.get("id"),
        seed=plan.get("seed"),
        rule=name,
        reconciliations=sum(row["kind"] == "reconciled" for row in journal),
        steps=len(seen),
        fills=observed.fill_count,
        parity=True,
        duplicate=market.duplicate,
        recovered=market.recovered,
        faults=market.faults,
    )
    write(folder / ("mock_faults.json" if faulted else "mock_clean.json"), result)
    return result
