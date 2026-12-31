"""muniQuant challenge 11. Run with Python 3.10+ and enter the key at the prompt."""
from __future__ import annotations

import csv
import fcntl
import getpass
import math
import sys
import time
from collections import deque
from pathlib import Path

from muniquant_client import APIError, Client, LOT_T, Rejected, Unauthorized

USE_EXAMPLES = False
SERVER = "https://qualifier.muniquant.org"
HERE = Path(__file__).resolve().parent
MIN_STRENGTH = 0.60
BASE_FRACTION = 0.20
MAX_FRACTION = 0.25
MAX_LOTS = 5
REFERENCE_BPS = 30.0
VARIANCE_POWER = 0.75
SPAN_DAYS = 8
BARS = 12
COST = 0.00025


def on_headline(n: dict) -> bool:
    try:
        return (n.get("category") == "PRODUCTION" and n.get("window") == "pre_open"
                and n.get("sentiment") == "positive"
                and MIN_STRENGTH <= float(n.get("strength") or 0) <= 1)
    except (ValueError, TypeError):
        return False


class Strategy:
    """Track only known headlines and completed prices. Orders are separate."""

    def __init__(self):
        self.variance = REFERENCE_BPS ** 2
        self.previous = None
        self.squares = []
        self.signals = set()
        self.last_step = None
        self.target = 0
        self.day = None

    def close_bar(self, mid: float, end_of_day: bool):
        if self.previous and mid:
            self.squares.append(((mid / self.previous - 1) * 10000) ** 2)
        self.previous = mid
        if end_of_day:
            if len(self.squares) == BARS:
                self.variance += 2 / (SPAN_DAYS + 1) * (sum(self.squares) / BARS - self.variance)
            self.squares.clear()

    def ingest(self, news):
        for item in news or []:
            bar = item.get("tradable_from_bar") or ""
            if on_headline(item) and bar[11:16] == "08:00":
                self.signals.add(bar[:10])

    def lots(self, mid, equity):
        fraction = BASE_FRACTION * (REFERENCE_BPS ** 2 / max(self.variance, 1)) ** VARIANCE_POWER
        budget = max(0, equity) / (LOT_T * mid * (1 + COST))
        return -min(MAX_LOTS, math.floor(budget * MAX_FRACTION), round(budget * fraction))

    def on_bar(self, msg, equity):
        # The first possible order is after the session's first tick.
        clock = msg.get("qualifier") or {}
        step = msg.get("step")
        if not isinstance(step, int) or (self.last_step is not None and step <= self.last_step):
            return None
        if self.last_step is not None and step != self.last_step + 1:
            self.previous = None
            self.squares.clear()
        self.last_step = step
        self.ingest(msg.get("news"))
        mid = msg.get("mid")
        self.close_bar(mid, (step + 1) % BARS == 0)
        bar = clock.get("next_bar") or ""
        if msg.get("recovered") or not mid or not bar or not clock.get("bar"):
            return None
        if self.day != bar[:10]:
            self.day = bar[:10]
            self.target = self.lots(mid, equity) if self.day in self.signals else 0
        return self.target


def seeded_strategy():
    strategy = Strategy()
    with (HERE / "prices_hourly.csv").open(newline="") as f:
        rows = deque(csv.DictReader(f), maxlen=60 * BARS)
    strategy.previous = float(rows[0]["open"])
    for row in rows:
        strategy.close_bar(float(row["close"]), row["timestamp"].endswith("19:00"))
    return strategy


def account(c):
    a = c.account()
    bot = a.get("bot") or {}
    if not bot.get("active") or "position" not in bot:
        raise SystemExit("An active bot key is required.")
    return int(bot["position"]), float(a["equity"]), int(a.get("position", 0))


def check_history(c):
    # Only an equality check. The strategy reads its inputs locally.
    response = c.http.get("/data/history/prices_daily.csv", headers={"X-API-Key": c.api_key},
                          timeout=30)
    local = (HERE / "prices_daily.csv").read_bytes()
    if response.status_code != 200 or response.content.splitlines() != local.splitlines():
        raise SystemExit("Unable to verify challenge 11 against the active history. No orders sent.")


def run(url: str, key: str) -> None:
    strategy = seeded_strategy()
    with Client(url, key, timeout=3, retries=1) as c:
        check_history(c)
        position, equity, net = account(c)
        if position:
            raise SystemExit("This bot already holds lots. Check for another instance.")
        round_id = None
        anchor = None
        offset = None
        uncertain = False
        limited_day = None
        entry_limit = MAX_LOTS
        for msg in c.stream():
            kind = msg.get("type")
            if round_id and msg.get("round") and msg["round"] != round_id:
                raise SystemExit("Round changed. Stopping.")
            if kind == "finished" or msg.get("state") == "finished" or msg.get("finished"):
                a = c.account()
                print(f"Session over, equity {a.get('equity')}, completed trades {a.get('completed_trades')}")
                return
            if kind == "snapshot":
                if msg.get("total_steps") != 2040 or not msg.get("qualifier"):
                    raise SystemExit("Unexpected session configuration.")
                round_id = msg.get("round")
                strategy.ingest(msg.get("news"))
                if msg.get("ts"):
                    offset = time.monotonic() - msg["ts"]
                uncertain = True
                print(f"connected, waiting for the session ... version=11.2 state={msg.get('state')} "
                      f"starts_in={msg.get('starts_in')}s")
                continue
            if kind == "hello":
                # A reconnect may follow a lost fill. Reconcile before the next adjustment.
                uncertain = True
            if kind != "tick":
                continue
            if msg.get("ts") and not msg.get("recovered"):
                lag = time.monotonic() - msg["ts"]
                offset = lag if offset is None else min(lag, offset)
            if isinstance(msg.get("step"), int) and msg["step"] % 120 == 0:
                print(f"Tick {msg['step'] + 1}/2040, bot position {position}")
            mid = msg.get("mid")
            marked = equity + net * LOT_T * (mid - anchor) if mid and anchor else equity
            target = strategy.on_bar(msg, marked)
            if target is None or msg.get("state") not in (None, "running"):
                continue
            clock = msg.get("qualifier") or {}
            try:
                # Refresh the account and warm the HTTP connection two ticks before the close.
                refresh = (clock.get("bar") or "").endswith("17:00")
                if uncertain or refresh:
                    position, equity, net = account(c)
                    anchor = mid
                    uncertain = False
                if limited_day != strategy.day:
                    limited_day, entry_limit = strategy.day, MAX_LOTS
                target = max(target, -entry_limit)
                if position == target:
                    continue
                if offset is not None and msg.get("ts") and time.monotonic() - offset - msg["ts"] > 0.4:
                    print("Late tick, deferring adjustment until current.")
                    continue
                delta = target - position
                side = "buy" if delta > 0 else "sell"
                uncertain = True
                qty = min(abs(delta), MAX_LOTS)
                try:
                    c.order(side, qty)
                except Rejected as exc:
                    # A 422 leaves the position unchanged. Only step down a new
                    # short. Never weaken a cover or assume a lost reply failed.
                    reason = str(exc.detail).lower()
                    if any(word in reason for word in ("paused", "closed", "inactive", "halted")):
                        raise
                    if side == "sell" and target < position <= 0:
                        entry_limit = abs(target) - 1
                        print(f"Sell refused, day limit now {entry_limit} lots.")
                        continue
                    raise
                position, equity, net = account(c)
                anchor = mid
                uncertain = False
                print(f"{clock.get('next_bar')} {side} {qty} -> {position} lots "
                      f"(target {target}), equity {equity:,.0f}")
            except Unauthorized:
                raise
            except APIError as exc:
                uncertain = True  # reconcile before trying again, including after a lost reply
                print(f"Account/order error {exc.status}, checking position next tick.")


if __name__ == "__main__":
    if len(sys.argv) > 3 or (len(sys.argv) >= 2 and sys.argv[1].rstrip("/") != SERVER):
        sys.exit(f"usage: python3 my_bot.py [{SERVER} [bot_key]]")
    with Path(__file__).open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("This bot is already running.")
        run(SERVER, sys.argv[2] if len(sys.argv) == 3 else getpass.getpass("Bot key: ").strip())
