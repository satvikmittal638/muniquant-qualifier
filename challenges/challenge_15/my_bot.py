"""Challenge 15 only. Adapted from qualifier_bot_template.py for whole-lot targets."""
from __future__ import annotations

import csv
import fcntl
import getpass
import json
import os
import tempfile
import math
import sys
import time
from collections import deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
from muniquant_client import APIError, Client, RateLimited, Unauthorized

USE_EXAMPLES = False
SERVER = "https://qualifier.muniquant.org"
ROOT = Path(__file__).resolve().parent
FIRST = date(2026, 12, 30)
DAYS = 170
VOL_LIMIT = 0.004
PAIR_LOTS = (3, 4, 4, 4, 5)    # Monday through Friday
FRIDAY_LOTS = 2
TUESDAY_OPEN = 3
RSI_LENGTH = 14
RSI_LOWER, RSI_UPPER = 30, 70
TRACK_BARS = 120 * 12
MAX_TARGET = 5
CLIP = 5
MAX_CLIPS = 2
TOTAL = DAYS * 12


def calendar():
    day = FIRST
    while True:
        if day.weekday() < 5:
            for hour in range(8, 20):
                yield f"{day} {hour:02d}:00"
        day += timedelta(days=1)


times = calendar()
BARS = [next(times) for _ in range(TOTAL)]
STEPS = {bar: i for i, bar in enumerate(BARS)}


class AdaptiveRSI:
    """Track the gross returns of a hypothetical RSI reversal, even when flat."""
    def __init__(self):
        self.returns = deque(maxlen=TRACK_BARS)
        self.last = None
        self.count = 0
        self.gain = self.loss = 0.0
        self.signal = 0

    def update(self, price):
        if self.last is None:
            self.last = price
            return
        # Score the just-finished bar with the signal known at its open.
        self.returns.append(self.signal * (price / self.last - 1))
        delta = price - self.last
        self.last = price
        up, down = max(0., delta), max(0., -delta)
        self.count += 1
        if self.count <= RSI_LENGTH:
            self.gain += up
            self.loss += down
            if self.count < RSI_LENGTH:
                return
            self.gain /= RSI_LENGTH
            self.loss /= RSI_LENGTH
        else:
            self.gain = ((RSI_LENGTH-1)*self.gain + up) / RSI_LENGTH
            self.loss = ((RSI_LENGTH-1)*self.loss + down) / RSI_LENGTH
        total = self.gain + self.loss
        value = 100*self.gain/total if total else 50
        if value <= RSI_LOWER:
            self.signal = 1
        elif value >= RSI_UPPER:
            self.signal = -1
        elif (value-50)*self.signal >= 0:
            self.signal = 0

    def lots(self):
        if len(self.returns) < TRACK_BARS or not self.signal:
            return 0
        gross = math.fsum(self.returns)
        return self.signal * ((gross > 0) - (gross < 0))


class Strategy:
    """Track the last five days of closes and morning news by tradable date."""
    def __init__(self, closes, adaptive=True, analyst=True):
        self.analyst = analyst
        self.analyst_bars = set()
        self.short_left = 0
        self.closes = deque(maxlen=61)
        self.rsi = AdaptiveRSI() if adaptive else None
        for price in closes:
            self.update(price)
        self.news = {}
        self.day = None
        self.reduced = False
        self.base = 0
        self.down = False
        self.open = None

    def update(self, price):
        if self.short_left:
            self.short_left -= 1
        self.closes.append(price)
        if self.rsi is not None:
            self.rsi.update(price)

    def on_headline(self, n):
        t = str(n.get("timestamp") or "").replace("T", " ")
        tradable = str(n.get("tradable_from_bar") or "").replace("T", " ")
        cat = n.get("category")
        if (self.analyst and cat == "ANALYST_RESEARCH" and n.get("sentiment") == "negative"
                and len(tradable) >= 16):
            self.analyst_bars.add(tradable[:16])
        if (len(t) >= 16 and "08:00" <= t[11:16] < "12:00"
                and t[:10] == tradable[:10] and n.get("sentiment") == "positive"
                and cat in ("INVENTORIES", "TRADE_POLICY")):
            group = self.news.setdefault(t[:10], {})
            group[cat] = min(group.get(cat, "23:59"), tradable[11:16])

    def on_bar(self, bar):
        """Target at the open of bar. Only previously closed prices are available."""
        if not bar:
            return 0
        day, hh = bar[:10], bar[11:16]
        if day != self.day:
            self.day = day
            dt = date.fromisoformat(day)
            self.weekday = dt.weekday()
            prices = list(self.closes)
            self.open = prices[-1]
            self.down = len(prices) >= 13 and self.open < prices[-13]
            up5 = len(prices) >= 61 and self.open > prices[-61]
            self.reduced = len(prices) >= 61 and sum(
                math.log(b / a)**2 for a, b in zip(prices, prices[1:])
            ) > 60 * VOL_LIMIT**2
            self.base = 0
            if self.weekday == 0:
                self.base = -2 if dt.month >= 7 else 0
            elif self.weekday == 1:
                self.base = -int(up5)
            elif self.weekday == 4:
                self.base = FRIDAY_LOTS

        want = self.base
        if self.weekday == 1 and hh == "08:00":
            want = TUESDAY_OPEN if self.down else 0
        if self.weekday == 2 and hh >= "14:00":
            want = -1
        headlines = self.news.get(day, {})
        if len(headlines) == 2 and max(headlines.values()) <= hh:
            want = PAIR_LOTS[self.weekday]
        if self.reduced:
            want = (1 if want >= 0 else -1) * ((abs(want) + 1) // 2)
        if self.rsi is not None:
            want += self.rsi.lots()
        want = max(-MAX_TARGET, min(MAX_TARGET, want))
        # One 12-bar short following negative analyst news after a >1% rally.
        # Check only at the first tradable open. Overlapping stories refresh the timer.
        if bar[:16] in self.analyst_bars:
            self.analyst_bars.discard(bar[:16])
            if len(self.closes) == 61 and self.closes[-1] / self.closes[0] > 1.01:
                self.short_left = 12
        return max(-MAX_TARGET, want - int(self.short_left > 0))


def seed():
    with (ROOT / "prices_hourly.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 18792 or rows[-1]["timestamp"] != "2026-12-29 19:00":
        raise ValueError("Unexpected history for challenge 15")
    return [float(rows[0]["open"])] + [float(row["close"]) for row in rows]


def log(*items):
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(stamp, *items, flush=True)


def verify(m):
    q = m.get("qualifier") or {}
    if (q.get("session") != 1 or m.get("total_steps") != TOTAL
            or q.get("rank_by") != "sharpe" or m.get("label") != "muniQuant Qualifier"):
        raise ValueError("Unexpected session, refusing to trade")
    if m.get("state") == "ready":
        if q.get("next_bar") != BARS[0]:
            raise ValueError("Wrong opening date")
    elif m.get("state") == "running":
        if STEPS.get(q.get("bar")) != m.get("step") or q.get("bar") not in STEPS:
            raise ValueError("Unexpected challenge clock")
    elif not m.get("finished") and m.get("state") != "finished":
        raise ValueError("Unrecognized market state")


def position(a):
    bot = a.get("bot") or {}
    if not bot.get("active") or bot.get("position") is None:
        raise ValueError("An active qualifier bot key is required")
    return int(bot["position"])


class Live:
    def __init__(self, c, checkpoint=None):
        self.c = c
        self.checkpoint = checkpoint
        self.cooldown = 0.
        self.seq = None
        self.strategy = Strategy(seed())
        # Per the guide, orders start after the first bar closes.
        self.strategy.on_bar(BARS[0])
        self.last = -1
        self.pos = None
        self.last_http = 0
        self.offset = 0
        self.order_times = deque()

    def sync(self):
        a = self.c.account()
        self.pos = position(a)
        self.last_http = time.monotonic()
        return a

    def process(self, msg, historical=False):
        q = msg.get("qualifier") or {}
        step = msg.get("step")
        mid = msg.get("mid")
        if not isinstance(step, int) or not 0 <= step < TOTAL or step <= self.last:
            return
        if step != self.last + 1 or not mid or not math.isfinite(float(mid)) or float(mid) <= 0:
            raise RuntimeError("Gap in price history")
        bar = BARS[step]
        nxt = BARS[step + 1] if step + 1 < TOTAL else None
        if q.get("bar") and q["bar"] != bar:
            raise ValueError("Session clock mismatch")
        if nxt and q.get("next_bar") and q["next_bar"] != nxt:
            raise ValueError("Next bar mismatch")
        self.last = step
        self.seq = msg.get("seq")
        received = time.monotonic()
        self.strategy.update(float(mid))
        for n in msg.get("news") or []:
            self.strategy.on_headline(n)
        target = self.strategy.on_bar(nxt)
        if step == 59 and self.checkpoint is not None and self.strategy.rsi is not None:
            # /ticks keeps 2,000 bars. Save the first 60 mids privately for a late
            # cold restart. No headlines, account information or credentials.
            try:
                with tempfile.NamedTemporaryFile("w", dir=self.checkpoint.parent, delete=False) as f:
                    json.dump([BARS[0], list(self.strategy.closes)[-60:]], f)
                os.replace(f.name, self.checkpoint)
            except OSError as exc:
                log("Checkpoint unavailable", type(exc).__name__)
        if msg.get("recovered"):
            log("Recovered bar", step)
        if historical or msg.get("recovered") or not nxt or not q.get("next_bar"):
            return
        if msg.get("state") not in (None, "running") or q.get("bar") != bar:
            return
        ts = msg.get("ts")
        def age():
            if isinstance(ts, (float, int)) and ts > 1e9:
                return time.time() + self.offset - ts
            return time.monotonic() - received

        if step == 0:
            log("First live tick", bar, "feed authenticated", bool(getattr(self.c, "feed_account", None)))
        if self.pos is None:
            # An ambiguous order outcome must be reconciled before trading again.
            self.sync()
        if self.pos == target:
            if time.monotonic() - self.last_http >= 3 or step % 120 == 119:
                a = self.sync()
                if step % 120 == 119:
                    log("Bars", step + 1, "equity", a.get("equity"), "position", self.pos,
                        "completed", a.get("completed_trades"))
            return

        if self.cooldown and time.monotonic() < self.cooldown:
            return
        for clip_no in range(MAX_CLIPS):
            if age() > (0.40 if clip_no == 0 else 0.34):
                log("Skipping stale order", step, "remaining", target - self.pos)
                break
            t = time.monotonic()
            while self.order_times and t - self.order_times[0] >= 1.0:
                self.order_times.popleft()
            if len(self.order_times) >= 5:
                log("Order rate limit", step)
                break
            before = self.pos
            delta = max(-CLIP, min(CLIP, target - before))
            self.order_times.append(t)
            self.pos = None
            result = self.c.order("buy" if delta > 0 else "sell", abs(delta))
            self.last_http = time.monotonic()
            filled = result.get("filled")
            log(step, nxt, f"order={delta:+d}", f"target={target:+d}",
                "filled", filled, f"{(self.last_http-t)*1000:.0f}ms")
            if type(filled) not in (int, float) or filled != abs(delta):
                self.sync()
                break
            self.pos = before + delta
            if self.pos == target:
                break

    def restore_prefix(self, ticks, last):
        # Only a cold restart can miss the first 1..40 prices. Each of those
        # news signals has expired by the current tick. RSI still needs the prices.
        if self.last != -1 or not ticks:
            return
        gap = ticks[0].get("step", -1)
        if not (0 < gap <= last - 1440 and last >= 2000):
            return
        prices = []
        if self.checkpoint is not None:
            try:
                bar, saved = json.loads(self.checkpoint.read_text())
                if (gap <= 60 and bar == BARS[0] and len(saved) == 60
                        and all(math.isfinite(p) and p > 0 for p in saved)
                        and all(t["mid"] == saved[t["step"]] for t in ticks if t["step"] < 60)):
                    prices = saved[:gap]
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                pass
        if prices:
            for value in prices:
                self.strategy.update(value)
            log("Restored opening prices from private checkpoint", gap)
        else:
            # The remaining prices cover every finite lookback. Disable
            # the recursive RSI rather than assume the missing initial values.
            self.strategy.rsi = None
            log("Incomplete opening history, RSI disabled for remaining bars")
        self.last = gap - 1

    def snapshot(self, msg):
        for n in msg.get("news") or []:
            self.strategy.on_headline(n)
        if self.last == -1:
            self.strategy.on_bar(BARS[0])
        last = msg.get("step", -1)
        if isinstance(last, int) and last > self.last:
            # Recover from a fresh snapshot without ever sending historical orders.
            # The API cursor is a sequence number, not a bar index.
            data = self.c.ticks(since=self.seq if isinstance(self.seq, int) else -1)
            ticks = data.get("ticks") or []
            if not ticks and last >= 2000 and isinstance(msg.get("seq"), int):
                ticks = self.c.ticks(since=msg["seq"]-1990).get("ticks") or []
            self.restore_prefix(ticks, last)
            for tick in ticks:
                if tick.get("step", -1) <= last:
                    self.process(tick, historical=True)
            if self.last != last:
                raise RuntimeError("Cannot reconstruct missing bars")
        self.sync()
        log("Snapshot", msg.get("state"), "step", self.last, "bot lots", self.pos)

    def run(self):
        m = self.c.market()
        verify(m)
        if m.get("finished") or m.get("state") == "finished":
            return
        a = self.sync()
        if m.get("state") == "ready" and (self.pos or a.get("position")):
            raise ValueError("Account is no longer flat at startup")
        log("Verified challenge 15, recovery enabled, adaptive RSI and analyst rule enabled, bot active, starts in", m.get("starts_in"), "seconds")
        # Reuse the HTTP connection to keep orders within a half-second tick.
        t = time.time()
        check = self.c.market()
        verify(check)
        if check.get("ts"):
            self.offset = check["ts"] - (t + time.time()) / 2
        log("connected, waiting for the session ...")
        for msg in self.c.stream():
            # The supplied client reconnects and yields any missed bars in order.
            kind = msg.get("type")
            if kind == "finished" or msg.get("state") == "finished" or msg.get("finished"):
                break
            try:
                if kind == "snapshot":
                    self.snapshot(msg)
                elif kind == "hello":
                    self.sync()
                elif kind == "tick":
                    self.process(msg)
            except Unauthorized:
                raise
            except RateLimited as exc:
                self.pos = None
                self.cooldown = time.monotonic() + max(.5, float(exc.retry_after or 0))
                log("Rate limited, waiting for fresh target after cooldown")
            except APIError as exc:
                self.pos = None
                log("API issue", exc.status, str(exc.detail)[:160], "will reconcile")
        log("End of session, last step", self.last)


def run(key):
    with httpx.Client(base_url=SERVER, timeout=4, limits=httpx.Limits(keepalive_expiry=30)) as http:
        with Client(SERVER, key, http=http, retries=0) as c:
            live = Live(c, ROOT / ".session15-open.json")
            for retry in range(6):
                try:
                    live.run()
                    break
                except (RuntimeError, ConnectionError, APIError) as exc:
                    if isinstance(exc, Unauthorized) or retry == 5:
                        raise
                    log("Resynchronizing after", type(exc).__name__)
                    time.sleep(1)
            time.sleep(1)
            a = c.account()
            log("Session over", "equity", a.get("equity"), "position", a.get("position"),
                "completed", a.get("completed_trades"), "bot lots", (a.get("bot") or {}).get("position"))
            m = c.market()
            if m.get("state") == "finished" or m.get("finished"):
                try:
                    live.checkpoint.unlink(missing_ok=True)
                except OSError:
                    log("Unable to remove temporary opening checkpoint")
            log("Status", m.get("state"), "Sharpe", (m.get("qualifier") or {}).get("sharpe"))
            log("Final metrics", {k: v for k, v in (m.get("qualifier") or {}).items()
                                  if "sharpe" in k or "return" in k or "score" in k})


if __name__ == "__main__":
    with open(__file__, "rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Challenge 15 bot is already running")
        run(getpass.getpass("Bot key: "))
