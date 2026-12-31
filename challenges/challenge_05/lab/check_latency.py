"""Offline timing and safety regression checks. No real client or order."""

import time
from threading import current_thread, main_thread

from challenges.challenge_03.bot.live import TickWriter
from harness.common import MARKET

from .extensions.priority import NAME
from .latency import OpeningWriter
from .my_bot import validate


class Fake:
    def __init__(self, delay):
        self.position = 0
        self.delay = delay
        self.calls = []
        self.reads = 0
        self.locked = False

    def state(self):
        return dict(
            bot=dict(active=True, position=self.position),
            position=self.position,
            equity=1e6,
            risk=dict(room_buy=20, room_sell=20, risk_locked=self.locked),
        )

    def account(self):
        if current_thread() == main_thread():
            self.reads += 1
        time.sleep(self.delay)
        return self.state()

    def order(self, side, qty, request_id):
        assert current_thread() == main_thread() and 1 <= qty <= 5
        self.calls.append((side, qty))
        self.position += qty if side == "buy" else -qty
        return dict(filled=qty, resting=False)


def msg(step):
    return dict(step=step, mid=2222, state="running")


def trial(cls):
    client = Fake(0.174)
    log = []
    w = cls(client, log.append, True, MARKET, client.state(), clock=time.monotonic)
    start = time.monotonic()
    measurements = []
    try:
        for step, q in [(10, 0), (11, 4), (12, -1)]:
            time.sleep(max(0, start + (step - 10) * 0.5 - time.monotonic()))
            t = time.monotonic()
            w.route(msg(step), q, lambda: True)
            measurements.append(round((time.monotonic() - t) * 1000, 2))
        assert client.calls == [("buy", 4), ("sell", 5)]
        assert client.reads == (2 if cls == TickWriter else 0)
        assert sum(v["kind"] == "prefetch_used" for v in log) == (2 if cls == OpeningWriter else 0)
        print(cls.__name__, "ms for prior bar, opening, exit", measurements)
    finally:
        if isinstance(w, OpeningWriter):
            w.close()


def guard(case):
    c = Fake(0)
    log = []
    now = [1.0]
    w = OpeningWriter(c, log.append, True, MARKET, c.state(), lambda: now[0])
    try:
        if case == "drift":
            c.position = 1
        if case == "locked":
            c.locked = True
        w.route(msg(10), 0, lambda: True)
        w.future.result(timeout=2)
        now[0] += 0.2
        if case == "expired":
            now[0] += 0.45
        if case == "reconnected":
            w.invalidate()
        if case == "pending":
            w.pending = dict(expected=2)
        w.route(msg(11), 4, lambda: case != "stale")
        if case in ("drift", "locked", "pending", "stale"):
            assert not c.calls
        else:
            assert c.calls == [("buy", 4)] and c.reads == 1
        if case in ("drift", "locked"):
            assert w.state == "HALTED"
        if case == "pending":
            assert w.state == "RECONCILING" and c.reads == 1
    finally:
        w.close()


if __name__ == "__main__":
    validate(NAME)
    for kind in [TickWriter, OpeningWriter]:
        trial(kind)
    for case in ["expired", "reconnected", "pending", "stale", "drift", "locked"]:
        guard(case)
    print("All account safeguards passed.")
