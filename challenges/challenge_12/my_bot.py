"""Challenge 12 qualifier bot. Run with no arguments for a private key prompt."""
from __future__ import annotations

import csv
import getpass
import math
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from muniquant_client import APIError, Client

USE_EXAMPLES = False
SERVER = "https://qualifier.muniquant.org"
ROOT = Path(__file__).resolve().parent
FIRST_DAY = date(2026, 12, 28)
TOTAL_STEPS = 170 * 12
MAX_LOTS = 5
COST_BPS = 2.5
BPS_PER_LOT = 23.0
LOOKBACK = 250
HALF_LIFE = 120  # baseline for the original replay
LIVE_HALF_LIFE = 60
SESSION_START = 1798568260.395564
HOUR_SIGMA = (43, 34, 33, 31, 25, 26, 34, 37, 33, 30, 32, 36)


@dataclass
class Day:
    supply: bool = False
    production: float | None = None
    analyst: int | None = None  # first eligible hour, never the publication hour

    def on_headline(self, n: dict, hour: int) -> None:
        tag = n.get("category"), n.get("window"), n.get("sentiment")
        if tag == ("SUPPLY_DISRUPTION", "pre_open", "positive") and hour == 8:
            self.supply = True
        if tag == ("PRODUCTION", "pre_open", "negative") and hour == 8:
            try:
                strength = float(n.get("strength"))
            except (TypeError, ValueError):
                strength = 0.5
            self.production = min(1.0, max(0.0, strength))
        if tag == ("ANALYST_RESEARCH", "intraday", "negative") and 9 <= hour <= 19:
            self.analyst = min(self.analyst or 20, hour)

    def factor(self) -> float:
        # About 30% of days have a production event with mean strength 0.5.
        return -0.30 if self.production is None else 0.20 + self.production


def ingest(days: dict[str, Day], news: list[dict]) -> None:
    for n in news or []:
        stamp = n.get("tradable_from_bar") or ""
        if len(stamp) >= 13 and stamp[11:13].isdigit():
            days.setdefault(stamp[:10], Day()).on_headline(n, int(stamp[11:13]))


def weekday_move(weekday: int, day: Day) -> float:
    """Approximate full-day effect in bps. Used only AFTER the close."""
    if weekday == 1:
        return 30 if day.supply else -120
    if weekday == 2:
        return -25 if day.analyst is not None else 100
    return 0


class Strategy:
    def __init__(self, production=True, risk_adjust=True, half_life=HALF_LIFE, wed_open=False):
        self.half_life = half_life
        self.wed_open = wed_open
        self.samples = deque(maxlen=LOOKBACK)
        self.variance = 1.0
        self.production = production
        self.risk_adjust = risk_adjust
        self.beta = 0.0

    def finish_day(self, weekday: int, day: Day, moves: list[float]) -> None:
        """Only complete days enter tomorrow's volatility and signal estimates."""
        if len(moves) != 12:
            return
        rv = sum((v / sd) ** 2 for v, sd in zip(moves, HOUR_SIGMA)) / 12
        self.variance += 0.22 * (rv - self.variance)
        if not self.production:
            return
        x = day.factor()
        y = sum(moves) - weekday_move(weekday, day)
        self.samples.append((x * y, x * x))
        # Weighted regression through zero, with a small ridge penalty.
        numerator, denominator = 0.0, 0.0
        decay = 0.5 ** (1 / self.half_life)
        for xy, xx in self.samples:
            numerator = decay * numerator + xy
            denominator = decay * denominator + xx
        if len(self.samples) >= 60:
            self.beta = max(-90, min(90, numerator / (denominator + 3)))

    def on_bar(self, weekday: int, hour: int, day: Day) -> int:
        """Target lots at the next open. day contains only news available then."""
        daily = self.beta * day.factor()
        risk = min(1.5, max(0.65, 0.35 + 0.65 * self.variance)) if self.risk_adjust else 1
        edge = daily
        if weekday == 1:
            edge += 30 if day.supply else -120
        elif weekday == 2:
            if day.analyst is not None and day.analyst <= hour:
                # The same approximate total impact is compressed for late news.
                remaining = 20 - day.analyst
                edge = daily - (25 - 2 * COST_BPS) * 12 / remaining
                if hour == 19:
                    edge -= 40
                return self.size(edge, risk)
            # No announcement YET. Odds of a quiet day increase over time.
            if hour >= 9:
                quiet = 0.2 / (0.2 + 0.8 * (19 - hour) / 11)
                edge += min(60, 100 * quiet)
                if daily < 0 and edge < 0:
                    return 0
                return min(2, self.size(edge - 10, risk)) if edge > 10 else 0
            if not self.wed_open:
                return 0
            # At 08:00 only the production forecast is available.
        edge = math.copysign(max(0, abs(edge) - 2 * COST_BPS), edge)
        return self.size(edge, risk)

    @staticmethod
    def size(edge: float, risk: float) -> int:
        return max(-MAX_LOTS, min(MAX_LOTS, round(edge / (BPS_PER_LOT * risk))))


def live_strategy():
    return Strategy(half_life=LIVE_HALF_LIFE, wed_open=True)


def history():
    """Stream announcements at their eligible opens in chronological order."""
    with (ROOT / "news.csv").open() as nf, (ROOT / "prices_hourly.csv").open() as hf:
        news = csv.DictReader(nf)
        item = next(news, None)
        for row in csv.DictReader(hf):
            stamp = row["timestamp"]
            events = []
            while item and item["tradable_from_bar"] <= stamp:
                if item["tradable_from_bar"] == stamp:
                    events.append(item)
                item = next(news, None)
            yield stamp, float(row["open"]), float(row["close"]), events


def warmup(strategy: Strategy) -> float:
    for stamp, opening, closing, events in history():
        hour = int(stamp[11:13])
        if hour == 8:
            day, moves = Day(), []
        for n in events:
            day.on_headline(n, hour)
        moves.append(10000 * math.log(closing / opening))
        if hour == 19:
            strategy.finish_day(date.fromisoformat(stamp[:10]).weekday(), day, moves)
    return closing


def bar_date(step: int) -> date:
    weeks, days = divmod(step // 12, 5)
    return FIRST_DAY + timedelta(days=weeks * 7 + days)


class Feed:
    def __init__(self, strategy: Strategy, close: float):
        self.strategy = strategy
        self.previous = close
        self.last = -1
        self.days: dict[str, Day] = {}
        self.moves = []
        self.complete = True

    def process(self, msg: dict) -> int | None:
        kind = msg.get("type")
        if kind in ("snapshot", "hello"):
            ingest(self.days, msg.get("news") or [])
            return None
        step = msg.get("step")
        if kind != "tick" or not isinstance(step, int) or not self.last < step < TOTAL_STEPS:
            return None
        ingest(self.days, msg.get("news") or [])
        current = bar_date(step)
        if step % 12 == 0:
            self.moves = []
            self.complete = True
        if step != self.last + 1 or not msg.get("mid") or not self.previous:
            self.complete = False
        if self.complete:
            self.moves.append(10000 * math.log(msg["mid"] / self.previous))
        self.previous = msg.get("mid")
        self.last = step
        if step % 12 == 11 and self.complete:
            self.strategy.finish_day(current.weekday(), self.days.get(str(current), Day()), self.moves)
        clock = msg.get("qualifier") or {}
        if msg.get("recovered") or not clock.get("bar") or not clock.get("next_bar"):
            return None
        nxt = bar_date(step + 1)
        hour = 8 + (step + 1) % 12
        if clock["next_bar"][:16] != f"{nxt} {hour:02}:00":
            print(f"Clock mismatch at step {step}, skipping")
            return None
        if str(nxt) not in self.days:
            return 0  # cannot infer an absent signal from an empty feed
        return self.strategy.on_bar(nxt.weekday(), hour, self.days[str(nxt)])


def bot_position(account: dict) -> int:
    bot = account.get("bot") or {}
    if bot.get("active") is not True or bot.get("position") is None:
        raise RuntimeError("An active qualifier bot key is required")
    return int(bot["position"])


class ServerClock:
    """Map server wall time to a monotonic clock, independent of local clock adjustments."""
    def __init__(self):
        self.offset = None

    def refresh(self, client):
        before = time.monotonic()
        market = client.market()
        after = time.monotonic()
        if market.get("start_at") not in (None, SESSION_START):
            raise RuntimeError("Session changed")
        stamp = market.get("ts")
        if isinstance(stamp, (int, float)) and after - before < 0.35:
            self.offset = stamp - (before + after) / 2
        return market

    def age(self, msg):
        stamp = msg.get("ts")
        if self.offset is None or not isinstance(stamp, (float, int)):
            return None
        return time.monotonic() + self.offset - stamp

    def current(self, client, msg):
        age = self.age(msg)
        if age is not None and -0.04 <= age <= 0.36:
            return True
        # An untrustworthy timestamp must not disable the entire session.
        # Confirm the step using the market endpoint, without replaying an old order.
        market = self.refresh(client)
        return market.get("state") == "running" and market.get("step") == msg.get("step")


def execute(client, msg, pos, want, clock, actions):
    """Up to two clips on one tick. Never repeat a clip with an uncertain outcome."""
    step = msg.get("step")
    if not clock.current(client, msg):
        print(f"step={step} superseded, waiting")
        return pos
    for clip in range(2):
        start = time.monotonic()
        while actions and start - actions[0] >= 1.05:
            actions.popleft()
        if pos == want or len(actions) >= 5:
            break
        delta = max(-5, min(5, want - pos))
        side = "buy" if delta > 0 else "sell"
        actions.append(start)
        result = client.order(side, abs(delta))
        elapsed = time.monotonic() - start
        fill = (result.get("fills") or [{}])[0]
        fill = fill if isinstance(fill, dict) else {}
        confirmed = result.get("filled") == abs(delta)
        pos = pos + delta if confirmed else bot_position(client.account())
        print(f"{msg['qualifier']['next_bar']} step={step} {side} {abs(delta)} "
              f"fill={fill.get('price')} fill_step={fill.get('step')} "
              f"mid={msg.get('mid')} position={pos:+} target={want:+} {elapsed*1000:.0f}ms")
        age = clock.age(msg)
        # Require a confirmed first fill, a warm connection, and enough time for a second order.
        if (not confirmed or fill.get("step") not in (None, step) or elapsed > .23
                or age is None or age < 0 or age + .5 * elapsed > .44):
            break
    return pos


def trade_stream(c, feed, account, clock):
    pos = bot_position(account)
    uncertain = False
    refresh_news = False
    last_check = -100
    actions = deque()
    for msg in c.stream(idle_timeout=75):
        kind = msg.get("type")
        if kind == "finished" or msg.get("state") == "finished":
            break
        step = msg.get("step")
        if kind in ("snapshot", "hello"):
            print(f"connected, waiting for the session ... {kind} {msg.get('state')} step={step}")
            if msg.get("start_at") not in (None, SESSION_START):
                raise RuntimeError("Session changed")
            uncertain = True
            refresh_news = msg.get("state") == "running"
        if kind == "tick" and isinstance(step, int) and step > feed.last + 1:
            refresh_news = True
        try:
            if refresh_news and not msg.get("recovered"):
                ingest(feed.days, c.news())
                refresh_news = False
            want = feed.process(msg)
            if kind == "tick" and step in (0, 11, 23, 35):
                print(f"Clock {msg.get('qualifier')}, tracked days={len(feed.days)}, age={clock.age(msg)}")
            if want is None:
                continue
            if uncertain:
                account = c.account()
                pos = bot_position(account)
                last_check = step
                uncertain = False
            mid = msg.get("mid")
            if mid and account.get("equity"):
                cap = min(MAX_LOTS, int(0.95 * account["equity"] / (mid * 25)))
                want = max(-cap, min(cap, want))
            if want != pos:
                pos = execute(c, msg, pos, want, clock, actions)
            elif step - last_check >= 7 or step % 12 == 9:
                # Refresh on idle ticks, usually two bars before the next open.
                # Use a short read timeout to avoid a queue of old ticks.
                timeout = c.http.timeout
                try:
                    c.http.timeout = .40
                    account = c.account()
                finally:
                    c.http.timeout = timeout
                pos = bot_position(account)
                last_check = step
            if step % 120 == 0:
                print(f"day {step//12+1}/170 equity={account.get('equity')} orders={account.get('trades')} completed={account.get('completed_trades')} "
                      f"beta={feed.strategy.beta:.1f} position={pos:+}")
        except APIError as exc:
            uncertain = True
            print(f"step={step} {type(exc).__name__} HTTP {exc.status}, resync next tick")


def run(url: str, key: str) -> None:
    if url.rstrip("/") != SERVER:
        raise ValueError("Use the challenge 12 qualifier server")
    strategy = live_strategy()
    feed = Feed(strategy, warmup(strategy))
    clock = ServerClock()
    with Client(SERVER, key, timeout=2.5, retries=0) as c:
        market = c.market()
        account = c.account()
        pos = bot_position(account)
        if market.get("state") == "finished":
            print("Session already finished. No orders sent.")
            return
        if (market.get("start_at") != SESSION_START or market.get("total_steps") != TOTAL_STEPS
                or market.get("profile") != "qualifier-2026-12"):
            raise RuntimeError("Unexpected session. No orders sent.")
        if market.get("state") == "ready" and (market.get("qualifier") or {}).get("next_bar") != f"{FIRST_DAY} 08:00":
            raise RuntimeError("Unexpected start date")
        market = clock.refresh(c)
        print(f"Account ready, position {pos}, beta {strategy.beta:.1f}, "
              f"starts in {market.get('starts_in')}s, half-life={strategy.half_life}")
        remaining = max(0, (market.get("starts_in") or 0) - 45)
        while remaining > 0:
            wait = min(remaining, 600)
            time.sleep(wait)
            remaining -= wait
            if remaining > 0:
                print(f"Waiting, about {remaining + 45:.0f}s until start")
        if market.get("state") == "ready":
            account = c.account()
            check = clock.refresh(c)
            print(f"Preflight {check.get('state')}, starts in {check.get('starts_in')}s")
        trade_stream(c, feed, account, clock)
        print(session_summary(c))


def session_summary(client):
    """The account endpoint may already represent the reset lobby."""
    if client.market().get("state") != "finished":
        return "Session over. The account has reset. See the saved result under Your challenges."
    account = client.account()
    if not account.get("trades") or client.market().get("state") != "finished":
        return "Session over. See the saved result under Your challenges."
    return (f"Session over, equity {account.get('equity')}, position {account.get('position')}, "
            f"completed trades {account.get('completed_trades')}. See Your challenges for Sharpe.")


if __name__ == "__main__":
    if sys.platform == "darwin":
        import fcntl
        lock = Path(__file__).open()
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another instance of this bot is already running.")
    if len(sys.argv) > 3:
        sys.exit("usage: python3 my_bot.py [server [bot_key]]")
    run(sys.argv[1] if len(sys.argv) >= 2 else SERVER,
        sys.argv[2] if len(sys.argv) == 3 else getpass.getpass("Key: "))
