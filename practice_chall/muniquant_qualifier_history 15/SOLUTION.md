# Challenge 15

The bot uses small weekday positions and switches its base target to long when both positive morning inventory and trade policy stories become tradable, resetting that target at the close. It adds one lot of adaptive RSI exposure until the midpoint exit and shorts one lot for 12 bars after a negative analyst story following a five-day rise above 1%, with the final position capped at five lots either way.

## Completed simulator session

**Challenge 15 finished with $1,030,738.50 in equity, a $30,738.50 gain (+3.07%) and an official Sharpe of 4.04.** The account reported 128 qualifying completed trades, one same-bar round trip and zero remaining lots. The bot stopped after the session.

| Measure | Result | Source |
|---|---:|---|
| Official Sharpe | 4.04 | Own simulator leaderboard row |
| Return | +3.07% | Own simulator leaderboard row |
| Completed trades | 128 | Account after completion |
| Filled orders | 296 | Server fills reconciled against local log |
| Estimated winners | 79 of 128 (61.7%) | Fill reconstruction excluding one same-bar loss |
| Reconstructed hourly Sharpe | 0.07363 | Hourly equity marked to mid |
| Reconstructed SR170 | 3.325 | Hourly Sharpe × √2,040 |
| Reconstructed maximum drawdown | 0.55% | Hourly equity marked to mid |

The official Sharpe and the research SR170 are on different scales. The official figure comes directly from the server. The other ratios use the local calculation described below. Replaying all 2,040 bars with actual fill prices gave the same final equity to the cent. The market field named `underlying_return_pct` describes the synthetic commodity.

All 296 order quantities matched. Three orders filled one bar late. At step 1,248 a delayed long entry and the following reversal filled together. The initial local calculation counted 129 exits including this loss. The server correctly excluded that same-bar round trip from its completed trade count. The [read-only checker](reconcile15.py) now handles that distinction. It collects fills during the session because the account returns only its last 100 fills. It does not save raw live prices or news. The local activity log records intended order times and acknowledgements. It does not contain the full price history.

The separate [log summary](session_review15.py) measured a median order response time of 171.5 ms and a 95th percentile of 206 ms. Peak observed exposure was five lots. The bot recorded no rate limits, partial fills, stale skips or API errors.

## Evidence from this folder

The two morning headlines appeared together on 195 days. From the first bar when both were tradable to that day's close, mean log return was +48.33 basis points before costs. Each full year was positive on average, from +28.15 to +68.21 basis points. The standard deviation across individual events was 121.97 basis points. Many trades lost money.

The strongest early pattern proved unreliable. Thursdays with no positive pre-open production story averaged +369.50 basis points through 2024 and only +12.88 across the next 25 cases. The bot ignores that signal.

## Base positions in simulated market time

| Day | Target without a pair | Target once the pair appears |
|---|---|---|
| Monday | From July through December short 2. From January through June stay flat. | Long 3 |
| Tuesday | Long 3 from 08:00 to 09:00 if Monday fell, otherwise flat. From 09:00 short 1 if the prior five trading days had a positive combined return, otherwise flat. | Long 4 |
| Wednesday | Flat until 14:00. Then short 1. | Long 4 |
| Thursday | Flat | Long 4 |
| Friday | Long 2 | Long 5 |

Both headlines must be positive and published on that date from 08:00 through 11:59. The bot checks each headline's first tradable bar. It never uses a future headline to decide whether to trade earlier. At each close, the next day's base target replaces the outgoing one. Only the net change trades. At session end the simulator liquidates any remaining position.

The bot calculates the root mean square of the previous 60 hourly log returns at each day's open. Above 0.40% it halves each base target, rounding magnitude up to a whole lot. At the final historical price of $1,500.50 per tonne, one 25-tonne lot represents about 3.75% of starting equity and five represent 18.76%. Exposure varies with price and equity. The bot submits orders of at most five lots. A second order is permitted on the same tick when the first fill is confirmed and enough time remains. The replay assumes both orders fill on time.

## One-lot RSI adjustment

The bot calculates Wilder RSI(14) from hourly closes. A hypothetical position goes long at 30 or below and short at 70 or above. It exits at the midpoint of 50 or reverses on the opposite extreme. Each completed bar contributes the prior hypothetical position times the simple hourly return to a rolling 1,440-bar history.

When the last 120 trading days of these hypothetical gross returns sum to a positive value, the bot adds the position to the base. When the sum is negative, it takes the opposite position. It adds zero during warm-up, when the sum is zero or when the indicator has exited. This component can hold overnight. The bot sends only the net change and counts costs on every actual order.

## One-lot analyst adjustment

At the first tradable bar for a negative `ANALYST_RESEARCH` headline, compare the most recent close with the close 60 trading bars earlier. A simple gain strictly above 1% starts a one-lot short for the next 12 trading bars, including the entry bar. Overnight and intraday news both qualify. A new qualifying story restarts the 12-bar timer. Stories never stack. This adjustment can carry across a day boundary. When it expires the bot removes the adjustment and follows the other rules.

The calculation first reduces the weekday or morning-pair target for volatility, then adds the RSI adjustment and clips to ±5 lots. The analyst adjustment subtracts one lot from this target, subject to the same cap. For example, a long target of four lots becomes three during an analyst short. Only the net position trades. There is no standalone entry for a positive trade-policy story.

The 158 qualifying historical stories corresponded to 155 unique entry bars. The market averaged −45.32 bp over the next 12 bars per story and −41.86 bp across 132 non-overlapping entries. The analyst addition improved all nine disjoint portfolio replays, although the p-value adjusted for the strongest of 486 related tests was about 0.10. This rule was selected using the history. Its future effect is uncertain.

## Historical replay

Each standalone test starts with $1,000,000. The replay charges 2.5 basis points per side on the traded quantity, including reversals and terminal liquidation. A trade runs from entry to flat or reversal. Resizing within a direction stays in the same trade. The hourly Sharpe includes flat hours and uses zero risk-free return. The optional annualized figure uses the square root of 3,024 hours per year.

| Period or scenario | Return | Completed | Winners | Hourly Sharpe | Max drawdown |
|---|---:|---:|---:|---:|---:|
| All 1,566 days | +42.17% | 1,264 | 60.8% | 0.0740 | 0.94% |
| Latest 170 days | +4.46% | 145 | 62.1% | 0.1009 | 0.34% |
| Latest 170 days, morning pair alone | +1.36% | 17 | 64.7% | 0.0521 | 0.26% |
| Latest 170 days, all orders delayed one bar | +3.36% | 145 | 62.8% | 0.0767 | 0.43% |

For comparison, the full-history hourly Sharpe multiplied by the square root of 2,040 is 3.343, up from 3.154 before the analyst addition. The latest 170 days scored 4.557 on this scale. All nine nonoverlapping 170-day periods ending at the history cutoff had positive returns, ranging from +2.15% to +8.72%. The history informed rule selection, including the most recent block. These are retrospective checks. A future session can behave differently.

## Connection recovery

The bot uses the exchange sequence cursor when replaying missed ticks. The feed retains up to 2,000 of 2,040 bars. At bar 60 it saves the first 60 mids to a private local file named `.session15-open.json` so a cold restart in the last 40 bars can reconstruct Wilder RSI. The file contains no API key or headlines. The bot removes it when the server confirms completion. If those early bars are missing and the checkpoint is unavailable, the bot disables the recursive RSI adjustment for the remaining bars and replays the available history for all other rules. Recovery never sends historical orders.

A rate-limit response pauses new orders for at least the indicated interval. The bot reconciles positions and acts on a fresh target afterward. It does not resend a stale order automatically.


[Offline setup and strategy walkthrough](../../challenges/15/README.md)

## Complete my_bot.py

```python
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
```
