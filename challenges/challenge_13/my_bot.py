"""Challenge 13. Adapted from qualifier_bot_template.py for a daily batch decision.

Run with the supplied muniquant_client.py alongside this file. The server is
pinned to this challenge. Leave the key off the command line for a hidden prompt.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
import csv
import json
from statistics import stdev
from getpass import getpass
from math import isfinite, log, sqrt
from pathlib import Path
import fcntl
import sys
from time import monotonic

from muniquant_client import APIError, Client

USE_EXAMPLES = False
SERVER = "https://qualifier.muniquant.org"
ROUND = "round-7-20261229T183857Z"
THRESHOLD = 0.60
LOTS = {-1: -3, 0: 0, 1: 1, 2: 2}
# Older Tuesday regime, dormant until supported by this session's closes.
OLD_MEAN = {False: 336, True: -84}  # log basis points by positive news presence
OLD_LOTS = {False: 4, True: -1}
NOISE_BPS = 150
MIN_EVIDENCE = 4.0
MIN_TUESDAYS = 2
WED_REVERSAL = -1
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


class Strategy:
    def __init__(self, threshold=THRESHOLD, allow_old=True):
        self.threshold = threshold
        self.allow_old = allow_old
        self.events = defaultdict(dict)
        self.tuesday = None
        self.evidence = 0.0
        self.samples = 0
        self.day = ""
        self.target = 0
        self.reason = "flat"

    @property
    def old(self):
        return self.allow_old and self.samples >= MIN_TUESDAYS and self.evidence >= MIN_EVIDENCE

    def on_headline(self, n):
        if n.get("category") != "ENERGY_COSTS":
            return
        start = (n.get("tradable_from_bar") or "").replace("T", " ")[:16]
        if not start.endswith(" 08:00"):
            return
        pair = (n.get("window"), n.get("sentiment"))
        if pair not in (("after_close", "positive"), ("after_close", "negative"),
                        ("pre_open", "positive")):
            return
        day = self.events[start[:10]]
        try:
            strength = float(n.get("strength"))
        except (ValueError, TypeError):
            return
        if 0 <= strength <= 1:
            day[pair] = max(day.get(pair, -1), strength)

    def on_bar(self, clock, mid):
        """Return a new whole-lot target once per date, including late reconnects."""
        start = (clock.get("next_bar") or "").replace("T", " ")[:16]
        if len(start) != 16 or start[:10] <= self.day:
            return None
        try:
            weekday = DAYS[date.fromisoformat(start[:10]).weekday()]
            price = float(mid)
        except (ValueError, TypeError):
            return None
        if not isfinite(price) or price <= 0:
            return None
        self.day = start[:10]
        at_open = start.endswith("08:00")
        news = self.events.pop(self.day, {})
        ap = news.get(("after_close", "positive"), -1)
        an = news.get(("after_close", "negative"), -1)
        pp = news.get(("pre_open", "positive"), -1)
        score = (ap >= self.threshold) + (pp >= self.threshold) - (an >= self.threshold)
        self.target = 0
        self.reason = "flat"

        # Score only a complete observed Tuesday. Compare N(mu, sigma²)
        # against N(0, sigma²), clipping the influence of any single day.
        prior = self.tuesday
        self.tuesday = None
        if weekday == "Wed" and prior and at_open and (clock.get("bar") or "")[:10] == prior[0]:
            _, opening, positive = prior
            r = 10000 * log(price / opening)
            mu = OLD_MEAN[positive]
            self.evidence += max(-6, min(6, mu * (r - mu / 2) / NOISE_BPS**2))
            self.samples += 1
        if weekday == "Tue" and at_open:
            self.tuesday = (self.day, price, ap >= 0)
            if self.old:
                self.target = OLD_LOTS[ap >= 0]
                self.reason = "Tuesday model"
        if weekday in ("Wed", "Thu", "Fri"):
            if self.old:
                if weekday == "Wed" and prior and not prior[2] and at_open:
                    self.target = WED_REVERSAL
                    self.reason = "Wednesday reversal"
            else:
                self.target = LOTS[score]
                self.reason = f"energy score {score:+d}"
        return self.target


class LiveStrategy(Strategy):
    """Link C with the historical Tuesday detector. No rolling fit in-session."""
    def __init__(self, daily, allow_old=True):
        super().__init__(allow_old=allow_old)
        self.closes = [float(d["close"]) for d in daily[-21:]]
        self.last_close = daily[-1]["date"]
        if len(self.closes) != 21 or min(self.closes) <= 0:
            raise ValueError("Need 21 completed daily closes")
        self.last_seen = -1

    @classmethod
    def from_file(cls):
        with Path(__file__).with_name("prices_daily.csv").open(newline="") as f:
            days = list(csv.DictReader(f))
        if days[-1]["date"] != "2026-12-25" or len(days) != 1566:
            raise ValueError("Check Challenge 13 history")
        return cls(days)

    def on_bar(self, clock, mid):
        bar = (clock.get("bar") or "").replace("T", " ")[:16]
        nxt = (clock.get("next_bar") or "").replace("T", " ")[:16]
        if not nxt or nxt[:10] <= self.day:
            return None
        try:
            price = float(mid)
        except (TypeError, ValueError):
            return None
        if not isfinite(price) or price <= 0:
            return None
        if bar.endswith("19:00") and bar[:10] > self.last_close:
            self.closes = self.closes[-20:] + [price]
            self.last_close = bar[:10]
        signals = self.events.get(nxt[:10], {})
        triple = sum(v >= self.threshold for v in signals.values()) == 3
        if super().on_bar(clock, price) is None:
            return None
        if self.old:
            return self.target
        # A missed daily close must never be replaced by a mid-day price.
        expected = date.fromisoformat(self.last_close)
        expected += timedelta(days=3 if expected.weekday() == 4 else 1)
        if self.day != expected.isoformat():
            self.reason += " (missing price history, base only)"
            return self.target
        r = [log(b/a) for a,b in zip(self.closes,self.closes[1:])]
        change = sum(r[-3:])
        if expected.weekday() < 2:
            limit = .75 * sqrt(3) * stdev(r)
            self.target = -1 if change > limit else (1 if change < -limit else 0)
            self.reason = f"Mon/Tue reversal prior={change:.5f} limit={limit:.5f}"
        elif triple:
            self.target = 0
            self.reason = "three conflicting groups"
        elif self.target > 0 and change > 0:
            self.target -= 1
            self.reason += " after rally"
        return self.target

    def absorb(self, tick):
        # Catch up daily state from compact ticks without trading historical bars.
        step = tick.get("step")
        if not isinstance(step, int) or step <= self.last_seen:
            return
        self.last_seen = step
        if step % 12 != 11 or step >= 2039:
            return
        i = step // 12
        current = date(2026, 12, 28) + timedelta(days=7*(i//5)+i%5)
        after = current + timedelta(days=3 if current.weekday()==4 else 1)
        self.on_bar({"bar":f"{current} 19:00","next_bar":f"{after} 08:00"}, tick.get("mid"))

    def restore(self, client):
        # Called after the current round's released headlines have been seeded.
        if self.last_seen < 0:
            self.load_checkpoint()
        gap = client.ticks(self.last_seen + 1 if self.last_seen >= 0 else -1, ROUND)
        if gap.get("round") != ROUND or gap.get("reset"):
            print("No complete price replay, using available state.")
            return
        for t in gap["ticks"]:
            self.absorb(t)
        print(f"Rebuilt through step={self.last_seen} Tuesday samples={self.samples}")

    def load_checkpoint(self):
        if not STATE.exists():
            return
        try:
            d = json.loads(STATE.read_text())
            if d["round"] != ROUND or d["version"] != 1:
                return
            for k in STATE_KEYS:
                setattr(self,k,d[k])
        except (OSError,ValueError,KeyError):
            print("State unavailable, replaying current session.")

    def checkpoint(self, step):
        self.last_seen = step
        d = {k:getattr(self,k) for k in STATE_KEYS}
        d.update(round=ROUND,version=1)
        try:
            tmp = STATE.with_suffix(".tmp")
            tmp.write_text(json.dumps(d))
            tmp.replace(STATE)
        except OSError:
            print("Could not persist state. In-memory trading continues.")


STATE = Path(__file__).with_name(".round13-state.json")
STATE_KEYS = ("day","last_close","closes","last_seen","tuesday","samples",
              "evidence","target","reason")


def position(account):
    bot = account.get("bot") or {}
    if not bot.get("active") or bot.get("position") is None:
        raise RuntimeError("An active bot key is required.")
    return int(bot["position"])


def trade(c, pos, target, bar):
    # A single order is faster than repeated account and market lookups.
    delta = max(-5, min(5, target - pos))
    if not delta:
        return pos
    side = "buy" if delta > 0 else "sell"
    result = c.order(side, abs(delta))
    filled = result.get("filled")
    new = pos + delta if filled == abs(delta) else position(c.account())
    print(f"{bar} {side} {abs(delta)} filled={filled} position={new:+d} target={target:+d}")
    return new


def run(url, key, model=None):
    if url.rstrip("/") != SERVER:
        raise SystemExit("Unexpected server for this challenge.")
    if model is None:
        model = LiveStrategy.from_file()
    live = isinstance(model, LiveStrategy)
    last_step = -1
    pos = None
    synced = False
    earliest_step = -1
    min_lag = None
    skipped = 0
    preserve = False
    with Client(SERVER, key, timeout=3, retries=1) as c:
        for msg in c.stream(on_reconnect=lambda _: print("Reconnecting to the market ...")):
            kind = msg.get("type")
            if msg.get("round") not in (None, ROUND):
                raise SystemExit("Different round detected. Stopping.")
            if kind == "finished" or msg.get("state") == "finished" or msg.get("finished"):
                break
            if kind in ("snapshot", "hello"):
                if not synced and msg.get("round") != ROUND:
                    raise SystemExit("Unable to verify round.")
                try:
                    pos = position(c.account())
                except APIError as err:
                    print(f"Account check failed ({err.status}), will resync.")
                    pos = None
                # A running snapshot may contain only recent headlines. Restore
                # this round's published news before taking an intraday decision.
                if msg.get("state") == "running":
                    latest = msg.get("step")
                    if isinstance(latest, int):
                        earliest_step = max(earliest_step, latest)
                    preserve = not model.day
                    try:
                        for headline in c.news():
                            model.on_headline(headline)
                        if live:
                            model.restore(c)
                            earliest_step = max(earliest_step, model.last_seen + 1)
                        preserve = False
                    except APIError as err:
                        print(f"News refresh failed ({err.status}), using feed and position.")
                min_lag = None
                synced = True
                print(f"connected, waiting for the session ... model={type(model).__name__} state={msg.get('state')} "
                      f"starts_in={msg.get('starts_in')} position={pos}")
            for n in msg.get("news") or ():
                model.on_headline(n)
            if kind == "tick" and msg.get("recovered") and live:
                model.absorb(msg)
            if kind != "tick" or not synced or msg.get("recovered"):
                continue
            clock = msg.get("qualifier") or {}
            bar = clock.get("bar") or ""
            step = msg.get("step")
            if not bar or not isinstance(step, int) or step <= last_step:
                continue
            last_step = step
            if not clock.get("next_bar"):
                continue  # server settles the last bar
            if step < earliest_step:
                continue
            # Compare delivery times relative to this connection's fastest
            # tick. Constant server/client clock offsets cancel completely.
            stamp = msg.get("ts")
            if isinstance(stamp, (float, int)) and 1e9 < stamp < 1e11:
                lag = monotonic() - stamp
                min_lag = lag if min_lag is None else min(min_lag, lag)
                if lag - min_lag > 0.75:
                    if live:
                        model.absorb(msg)
                    print(f"Skipping queued step {step}")
                    skipped += 1
                    if skipped >= 2:
                        # Re-anchor from the server's current step after a
                        # persistent clock shift or a real stream backlog.
                        try:
                            market = c.market()
                            if isinstance(market.get("step"), int):
                                earliest_step = max(earliest_step, int(market["step"]))
                        except APIError:
                            pass
                        min_lag = None
                        skipped = 0
                    continue
                skipped = 0
            if preserve and not model.day and not clock["next_bar"].endswith("08:00"):
                if pos is None:
                    try:
                        pos = position(c.account())
                    except APIError:
                        continue
                model.day = clock["next_bar"][:10]
                model.target = pos
                print(f"Holding existing position until next open, position={pos}")
            new = model.on_bar(clock, msg.get("mid"))
            if new is not None:
                print(f"{model.day} {model.reason} target={new:+d} evidence={model.evidence:.2f}")
            try:
                # Refresh before the close so the HTTP connection is warm.
                if pos is None or bar[11:16] == "17:00":
                    pos = position(c.account())
                # One attempt per fresh bar. After an uncertain fill, read
                # our actual position before sending any additional order.
                if pos != model.target:
                    pos = trade(c, pos, model.target, bar)
            except APIError as err:
                print(f"{bar} API error {err.status}, reconciling before retry.")
                pos = None
            if live and new is not None:
                model.checkpoint(step)
        a = c.account()
        print(f"session over, equity={a.get('equity')} completed={a.get('completed_trades')} "
              f"position={a.get('position')} pnl={a.get('pnl')}")


if __name__ == "__main__":
    if len(sys.argv) > 3:
        sys.exit("usage: python3 my_bot.py [server [bot_key]]")
    with Path(__file__).open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("This bot is already running.")
        if len(sys.argv) == 3:
            key = sys.argv[2]
        elif sys.stdin.isatty():
            key = getpass("Password: ")
        else:
            key = sys.stdin.readline()
        if not key.strip():
            sys.exit("Missing bot key.")
        run(sys.argv[1] if len(sys.argv) > 1 else SERVER, key.strip())
