"""Challenge 10 qualifier. Run with ../../.venv/bin/python -u my_bot.py"""
from __future__ import annotations

import csv
import getpass
import time
from collections import deque
from datetime import date, timedelta
from pathlib import Path

from muniquant_client import APIError, Client, Rejected

USE_EXAMPLES = False
SERVER = "https://qualifier.muniquant.org"
OPEN_LOTS = 3
INTRADAY_LOTS = 1
SHORT_LOTS = 1
NOON_LOTS = 1
EXTRA_RISE_LOTS = 1
MIN_RALLY_BP = 60
STREAK = 3
HOLD = 2
BARS = 170 * 12
FIRST = date(2026, 12, 25)
HERE = Path(__file__).resolve().parent


def on_headline(n: dict, clock: dict) -> int:
    """Lots for one bar only. Multiple headlines take the largest target."""
    if n.get("category") != "ENERGY_COSTS" or not clock.get("next_bar"):
        return 0
    if (n.get("tradable_from_bar") or "")[:16] != clock["next_bar"][:16]:
        return 0
    if n.get("sentiment") != "positive":
        return 0
    if clock["next_bar"][11:16] == "08:00":
        return OPEN_LOTS
    return INTRADAY_LOTS


class Strategy:
    def __init__(self, previous_close: float | None):
        self.last = -1
        self.price = previous_close
        self.rises = 0
        self.falls = 0
        self.noon = 0
        self.until = self.extra_until = -1
        self.closes = deque(maxlen=4)

    def on_bar(self, msg: dict) -> int | None:
        """A tick closes step k. Only a current tick can target step k+1."""
        step = msg.get("step")
        if not isinstance(step, int) or step <= self.last:
            return None
        if step != self.last + 1:
            self.price = None
            self.rises = self.falls = self.noon = 0
            self.until = self.extra_until = -1
            self.closes.clear()
        self.last = step
        if step % 12 == 0:
            self.rises = self.falls = self.noon = 0
            self.until = self.extra_until = -1
            self.closes.clear()
        mid = msg.get("mid")
        up = mid is not None and self.price is not None and mid > self.price
        self.rises = self.rises + 1 if up else 0
        down = mid is not None and self.price is not None and mid < self.price
        self.falls = self.falls + 1 if down else 0
        self.price = mid
        self.closes.append(mid)
        # At the close of 11:00 count only the signs of 09, 10 and 11.
        # The extra lot is held for 12:00, 13:00 and 14:00 only.
        if step % 12 == 3:
            self.noon = NOON_LOTS * ((self.falls >= 3) - (self.rises >= 3))
        elif step % 12 >= 6:
            self.noon = 0
        if self.rises >= STREAK and step % 12 + HOLD < 12:
            self.until = step + HOLD
            # Four consecutive rises, with the last three gaining at least 60 bp.
            # Refresh the extra lot independently, without piling up entries.
            if self.rises >= 4 and mid * 10000 >= self.closes[0] * (10000 + MIN_RALLY_BP):
                self.extra_until = step + HOLD
        clock = msg.get("qualifier") or {}
        if msg.get("recovered") or not clock.get("bar") or mid is None:
            return None
        if not clock.get("next_bar"):
            return 0
        long = max((on_headline(n, clock) for n in msg.get("news") or []), default=0)
        short = SHORT_LOTS if step < self.until else 0
        extra = EXTRA_RISE_LOTS if step < self.extra_until else 0
        return long + self.noon - short - extra


def bar_at(step: int) -> str:
    day, hour = divmod(step, 12)
    # FIRST is Friday. Each following Monday starts a new calendar week.
    return f"{FIRST + timedelta(days=day + 2*((day+4)//5))} {hour+8:02}:00"


def verify_market(m: dict) -> None:
    clock = m.get("qualifier") or {}
    step = m.get("step")
    if (m.get("total_steps") != BARS or m.get("steps_per_day") != 12
            or not isinstance(step, int) or not -1 <= step < BARS
            or (step < BARS-1 and (clock.get("next_bar") or "")[:16] != bar_at(step+1))):
        raise RuntimeError("Unexpected session clock. Check the selected challenge.")


def read_account(c: Client) -> tuple[int, float, int]:
    a = c.account()
    bot = a.get("bot") or {}
    if not bot.get("active") or "position" not in bot:
        raise RuntimeError("An active bot key is required.")
    return int(bot["position"]), float(a.get("equity") or 0), int(a.get("position_limit", 20))


def bounded(target: int, mid: float, equity: float, limit: int) -> int:
    # Use the cached equity and a conservative price for either direction.
    # The server checks the shared account against current limits on each fill.
    if not mid or mid <= 0:
        return 0
    cap = max(0, min(20, limit, int(equity // (mid * 25 * 1.00025))))
    return max(-cap, min(cap, target))


def trade(c: Client, algo: Strategy) -> None:
    # Warm the HTTP connection during quiet stretches. No preliminary REST
    # reads on an order tick, since each bar lasts only half a second.
    pos = None
    equity, limit = 0., 0
    last_http = -100
    for msg in c.stream():
        kind = msg.get("type")
        if kind == "finished" or msg.get("state") == "finished":
            return
        if kind in ("snapshot", "hello"):
            print("feed", kind, msg.get("state"), "step", msg.get("step"))
            pos = None  # reconcile this bot's lots following a connection change
            try:
                pos, equity, limit = read_account(c)
                print("bot active, position", pos, "lots")
                last_http = -100 if msg.get("state") == "ready" else (msg.get("step") or -1)
            except APIError as exc:
                print("account unavailable", exc.status)
            continue
        if kind != "tick":
            continue
        want = algo.on_bar(msg)
        step = algo.last
        if want is None:
            continue
        clock = msg.get("qualifier") or {}
        if (clock.get("bar") or "")[:16] != bar_at(step):
            raise RuntimeError("Unexpected live bar. Stopping.")
        if step == BARS - 1:
            continue  # server liquidates at the last close
        if step % 120 == 0:
            print(f"step {step}/{BARS} position {pos} lots")
        want = bounded(want, msg.get("mid"), equity, limit)
        if pos is None or (want == pos and step - last_http >= 6):
            try:
                pos, equity, limit = read_account(c)
                last_http = step
            except APIError as exc:
                print(step, "reconciliation failed", exc.status)
                pos = None
            continue
        if want == pos:
            continue
        # Do not chase an entry while draining a delayed socket backlog.
        ts = msg.get("ts")
        if isinstance(ts, (int, float)) and ts > 1e9 and time.time() - ts > 0.37:
            if pos == 0:
                print(step, "skipped stale entry")
                continue
            want = 0
        delta = want - pos
        if abs(delta) > 5:
            # A missed exit can leave the old short through the next open.
            # Only move toward the desired position, in one clip per tick.
            delta = max(-5, min(5, delta))
            want = pos + delta
        before = time.monotonic()
        try:
            side = "buy" if delta > 0 else "sell"
            try:
                result = c.order(side, abs(delta))
            except Rejected:
                # HTTP 422 means zero lots filled. On a refused reversal,
                # try closing only our known position once. Never do this
                # after a timeout, rate limit or uncertain response.
                if pos * want >= 0:
                    raise
                print(step, "reversal refused, trying to flatten", pos, "lots")
                delta, want = -pos, 0
                result = c.order(side, abs(delta))
            filled = result.get("filled")
            if filled != abs(delta):
                print(step, "unexpected fill, reconciling")
                pos, equity, limit = read_account(c)
            else:
                pos = want
            elapsed = round(1000 * (time.monotonic() - before))
            fills = result.get("fills") or []
            at = fills[0].get("step") if fills else None
            print(f"{step} {clock.get('bar')} {delta:+d} -> {pos:+d} lots  {elapsed}ms fill step {at}")
        except APIError as exc:
            # A timeout can hide a successful fill. Never repeat blindly.
            print(step, "order uncertain or refused", exc.status)
            pos = None
            try:
                pos, equity, limit = read_account(c)
            except APIError:
                pass
        last_http = step


def run(key: str) -> None:
    with (HERE / "prices_hourly.csv").open(newline="") as f:
        last = list(csv.DictReader(f))[-1]
    if last["timestamp"] != "2026-12-24 19:00" or float(last["close"]) != 2461.5:
        raise RuntimeError("Wrong history folder.")
    with Client(SERVER, key, timeout=3, retries=0) as c:
        m = c.market()
        if m.get("state") == "finished":
            print("Session has already finished.")
            return
        verify_market(m)
        read_account(c)
        print("connected, waiting for the session ...", m.get("starts_in"), "seconds")
        # No order is possible at the first open. Discard any stale snapshot news.
        algo = Strategy(float(last["close"]))
        trade(c, algo)
        c.retries = 3
        a = c.account()
        print("session over", {k: a.get(k) for k in ("equity", "pnl", "position", "completed_trades", "sharpe")
                              if isinstance(a.get(k), (int, float))})
        if isinstance(a.get("completed_trades"), list):
            print("completed trades", len(a["completed_trades"]))
        print("bot position", (a.get("bot") or {}).get("position"))
        print("final clock", c.market().get("qualifier"))


if __name__ == "__main__":
    run(getpass.getpass("Bot key: ").strip())
