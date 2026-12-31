"""Challenge 6. Adapted from qualifier_bot_template.py for delayed daily targets.
Run with a dedicated bot key. No history files are needed at runtime.
"""
from __future__ import annotations

import math
import sys
from datetime import date, timedelta
from getpass import getpass

from muniquant_client import APIError, Client, Unauthorized

USE_EXAMPLES = False
MIN_STRENGTH = 0.60
WED_SHORT = 3
LONG_LOTS = {2: 2, 3: 2, 4: 1}  # Wednesday, Thursday, Friday
BASE_SHORT = 2
MAX_SHORT = 3
RETURN_STEP = 0.01
DAY = timedelta(days=1)


def day_of(stamp):
    try:
        return date.fromisoformat(str(stamp)[:10])
    except ValueError:
        return None


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


class Strategy:
    def __init__(self):
        self.close = {}
        self.observed = set()
        self.events = set()
        self.uncertain = set()
        self.last_step = -1

    def on_headline(self, n):
        if not isinstance(n, dict) or n.get("category") != "TRADE_POLICY":
            return
        if n.get("window") != "after_close" or n.get("sentiment") != "negative":
            return
        published = day_of(n.get("timestamp"))
        tradable = day_of(n.get("tradable_from_bar"))
        if published is None and tradable is not None:
            published = tradable - DAY
        if published is None or published.weekday() > 2:
            return
        strength = number(n.get("strength"))
        if strength is None:
            self.uncertain.add(published)
        elif strength >= MIN_STRENGTH:
            self.events.add(published)

    def on_bar(self, trading_day):
        """Whole lots at the next open. Only Wed–Fri can have a position."""
        wd = trading_day.weekday()
        if wd not in LONG_LOTS:
            return 0
        source = trading_day - 2 * DAY  # Mon–Wed, so there is no intervening weekend
        signal = source in self.events
        if not signal and (source not in self.observed or source in self.uncertain):
            return 0
        if wd == 2:
            return -WED_SHORT if signal else LONG_LOTS[wd]

        last = self.close.get(trading_day - DAY)
        if not last or source not in self.close:
            return 0
        if signal:
            move = last / self.close[source] - 1
            change = math.floor(move / RETURN_STEP + 0.5 + 1e-10)
            return -max(0, min(MAX_SHORT, BASE_SHORT - change))
        earlier = self.close.get(trading_day - 3 * DAY)
        return LONG_LOTS[wd] if earlier and last > earlier else 0

    def update(self, msg):
        """Return a lot target, or None for messages on which we cannot trade."""
        kind = msg.get("type")
        if kind not in ("tick", "snapshot"):
            return None
        news = msg.get("news")
        for n in news or []:
            self.on_headline(n)
        if kind == "snapshot":
            return None
        step = msg.get("step")
        if isinstance(step, int):
            if step <= self.last_step:
                return None
            self.last_step = step

        clock = msg.get("qualifier") or {}
        bar = clock.get("bar") or ""
        today = day_of(bar)
        if today is None or msg.get("recovered"):
            return None
        if bar[11:16] == "19:00":
            mid = number(msg.get("mid"))
            if mid and mid > 0:
                self.close[today] = mid
            # A missing batch cannot establish the absence of an event.
            if isinstance(news, list):
                self.observed.add(today)
        upcoming = day_of(clock.get("next_bar"))
        if upcoming is None:
            return None  # the server liquidates at session end
        return self.on_bar(upcoming)


def trade(c, log=print):
    strategy = Strategy()
    pos = None
    log("connected, waiting for the session ...")
    for msg in c.stream():
        kind = msg.get("type")
        if kind == "finished" or (kind in ("snapshot", "hello") and msg.get("state") == "finished"):
            log("session over")
            break
        if kind in ("snapshot", "hello"):
            pos = None
        want = strategy.update(msg)
        if want is None:
            continue
        bar = (msg.get("qualifier") or {}).get("bar") or ""
        try:
            # Refresh before each decision. Send the order first on the closing
            # tick, to avoid several HTTP round trips during the 0.5 s window.
            if pos is None or bar[11:16] == "18:00":
                pos = c.position()
            if want == pos:
                continue
            delta = want - pos
            side = "buy" if delta > 0 else "sell"
            qty = min(5, abs(delta))
            c.order(side, qty)
            pos = c.position()
            log(f"{bar} {side} {qty}, target {want:+d}, position {pos:+d}")
            if pos != want:
                pos = None
        except Unauthorized:
            raise
        except APIError as exc:
            # On an uncertain fill, read actual bot lots before any new order.
            pos = None
            log(f"{bar} {type(exc).__name__}, checking position next tick")


def run(url: str, key: str) -> None:
    with Client(url, key, retries=0) as c:
        trade(c)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python3 my_bot.py <server url> [bot key]")
    key = sys.argv[2] if len(sys.argv) == 3 else getpass("Bot key (hidden): ").strip()
    if not key:
        sys.exit("Missing bot key")
    run(sys.argv[1], key)
