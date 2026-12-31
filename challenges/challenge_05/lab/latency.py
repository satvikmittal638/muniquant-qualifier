"""One read-only task before the next opening or opening exit. Orders stay serialized."""

from concurrent.futures import ThreadPoolExecutor

from challenges.challenge_03.bot.live import TickWriter
from harness.client import official


class AccountReader:
    def __init__(self, client, clock):
        self.live = client
        self.clock = clock
        self.cached = None
        self.used = False

    def read(self):
        started = self.clock()
        account = self.live.account()
        return started, self.clock(), account

    def account(self):
        snapshot, self.cached = self.cached, None
        if snapshot is not None:
            started, finished, data = snapshot
            now = self.clock()
            if 0 <= now - finished <= 0.42 and 0 <= now - started <= 0.58:
                self.used = True
                return data
        return self.live.account()

    def order(self, *args, **kwargs):
        self.cached = None
        return self.live.order(*args, **kwargs)


class OpeningWriter(TickWriter):
    """Only the immediately preceding tick may supply a single account read."""

    def __init__(self, client, log, enabled, rules, account, clock):
        self.reader = AccountReader(client, clock)
        super().__init__(self.reader, log, enabled, rules, account, clock=clock)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="c5-read")
        self.future = None
        self.expected = None

    def invalidate(self):
        self.expected = None
        self.reader.cached = None
        self.checked = float("-inf")

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def route(self, msg, target, fresh):
        step = msg["step"]
        expected, self.expected = self.expected, None
        self.reader.used = False
        ok = (
            self.enabled
            and self.pending is None
            and self.state == "RUNNING"
            and fresh()
            and not msg.get("recovered")
            and not msg.get("finished")
            and msg.get("state") == "running"
            and self.clock() >= self.retry_at
        )
        if (
            ok
            and expected == (step, self.position)
            and self.future.done()
            and target != self.position
            and abs(target) <= 4
            and abs(self.position) <= 4
        ):
            try:
                start, end, data = self.future.result()
            except official.APIError:
                self.invalidate()
            else:
                # Fall back to a current account read near any gross or room boundary.
                equity = data.get("equity", 0)
                room = data.get("risk", {}).get(
                    "room_buy" if target > self.position else "room_sell"
                )
                if (
                    equity
                    > 2 * max(abs(target), abs(self.position)) * msg["mid"] * self.rules["lot"]
                    and room is not None
                    and room >= abs(target - self.position)
                ):
                    self.reader.cached = (start, end, data)
        try:
            super().route(msg, target, fresh)
        finally:
            self.reader.cached = None
        if self.reader.used:
            self.log(dict(kind="prefetch_used", step=step))
        # Submit only after all previous fills are known. Avoid a queue of delayed reads.
        if (
            step % 12 in (10, 11)
            and step < 2038
            and self.enabled
            and self.state == "RUNNING"
            and self.pending is None
            and self.position == target
            and self.clock() >= self.retry_at
            and not msg.get("recovered")
            and msg.get("state") == "running"
            and fresh()
            and (self.future is None or self.future.done())
        ):
            self.expected = (step + 1, self.position)
            self.future = self.pool.submit(self.reader.read)
