"""Challenge 9 qualifier bot. Run beside muniquant_client.py and the two CSV inputs."""
from __future__ import annotations

import csv
from getpass import getpass
import math
import sys
import time
from threading import Timer

import httpx
from collections import defaultdict, deque
from datetime import datetime, timedelta
from pathlib import Path

from muniquant_client import APIError, Client, Unauthorized

USE_EXAMPLES = False
ROOT = Path(__file__).resolve().parent
MAX_LOTS = 4                 # Friday long, about 21.7% at $2,172 / tonne
FRIDAY_SHORT = -1
WEEKDAY_LOTS = 1             # one order even on a full reversal into Friday
if max(MAX_LOTS + WEEKDAY_LOTS, MAX_LOTS - FRIDAY_SHORT,
       WEEKDAY_LOTS - FRIDAY_SHORT, 2*WEEKDAY_LOTS) > 5:
    raise ValueError("Targets must fit a single five-lot order")
TRADE_BAND = 0.80            # distance from current holding in continuous lots
LOOKBACK = 120               # completed trading days
LOW, HIGH = 1.5, 3.5         # blend between recent and historical energy rules
ENERGY_WEIGHT = 0.65
REPEAT_BONUS = 0.85
DEMAND_WEIGHT = 0.50
SUPPLY_WEIGHT = 0.60
DEMAND_THRESHOLD = 0.90
REVERSAL_WEIGHT = 0.50


def stamp(value):
    return str(value or "")[:16].replace("T", " ")


def following(bar):
    dt = datetime.strptime(bar, "%Y-%m-%d %H:%M")
    dt += timedelta(hours=1 if dt.hour < 19 else 13)
    if dt.weekday() == 5:
        dt += timedelta(days=2)
    return dt.strftime("%Y-%m-%d %H:%M")


def move(start, end):
    return 10000 * math.log(end / start)


class Strategy:
    def __init__(self, initial):
        self.model = "blend"
        self.missing_release = ""
        self.reversal_weight = REVERSAL_WEIGHT
        self.prices = deque([initial], maxlen=73)
        self.daily = deque(maxlen=3)
        self.events = deque(maxlen=LOOKBACK)
        self.news = defaultdict(dict)
        self.last = ""
        self.next = ""
        self.day = ""
        self.alpha = 0.0
        self.energy = self.demand = self.supply = 0
        self.weighted_demand = self.pressure = 0.0
        self.event_price = None
        self.hours = 0
        self.opening = None
        self.sigma = 40.0

    def on_headline(self, n):
        """Only use released headlines, keyed to their first legal fill."""
        when = stamp(n.get("tradable_from_bar"))
        cat, side = n.get("category"), n.get("sentiment")
        if when[:10] < self.day or len(when) != 16 or side not in ("positive", "negative"):
            return
        if cat not in ("ENERGY_COSTS", "PHYSICAL_DEMAND", "SUPPLY_DISRUPTION"):
            return
        try:
            strength = float(n.get("strength") or 0)
        except (TypeError, ValueError):
            strength = 0
        if not 0 <= strength <= 1:
            strength = 0
        # The snapshot, recovered feed and CSV can contain the same item.
        key = (stamp(n.get("timestamp")), cat, side, round(strength,3), n.get("window"))
        self.news[when[:10]][key] = when

    def start_day(self, day, first_bar):
        self.day = day
        self.friday = datetime.strptime(day, "%Y-%m-%d").weekday() == 4
        self.opening = self.prices[-1] if first_bar.endswith("08:00") else None
        for stale in [d for d in self.news if d < day]:
            del self.news[stale]
        if len(self.prices) >= 25:
            vals = list(self.prices)
            rms = math.sqrt(sum(move(a, b)**2 for a, b in zip(vals, vals[1:])) / (len(vals)-1))
            self.sigma = max(20, rms)
        seen = [x for x in self.events if x is not None]
        evidence = sum(seen) / math.sqrt(len(seen)) if len(seen) >= 12 else 0
        self.alpha = min(1, max(0, (evidence - LOW) / (HIGH - LOW)))
        self.event_price = None
        self.hours = 0

    def prepare(self, bar):
        """Rebuild today's scores as of the next open. Safe to repeat on a tick."""
        if bar[:10] != self.day:
            self.start_day(bar[:10], bar)
        self.energy = self.demand = self.supply = 0
        self.weighted_demand = self.pressure = 0.0
        self.negative_after_close = False
        for (_, cat, side, strength, window), when in self.news.get(self.day, {}).items():
            if when > bar:
                continue
            sign = 1 if side == "positive" else -1
            if cat == "ENERGY_COSTS" and window in ("pre_open", "intraday"):
                self.energy -= sign
                if window == "intraday" and sign < 0 and self.event_price is None and when == bar:
                    self.event_price = self.prices[-1]
                    self.hours = 20 - int(bar[11:13])
            elif cat == "PHYSICAL_DEMAND":
                self.demand += sign
                self.weighted_demand += sign*(.5+strength)
                if window == "after_close" and sign < 0:
                    self.negative_after_close = True
                if sign > 0 or window == "after_close":
                    self.pressure += strength
            elif cat == "SUPPLY_DISRUPTION":
                self.supply -= sign

    def close(self, bar, price):
        """Record a close exactly once. Never use the next bar's close for a decision."""
        if bar <= self.last or not math.isfinite(price) or price <= 0:
            return
        if self.next and bar != self.next:
            # Unrecoverable gap or late start. Do not join prices across a gap.
            self.prices.clear()
            self.prices.append(price)
            self.daily.clear()
            self.events.clear()
            self.event_price = self.opening = None
            self.day = bar[:10]
            self.friday = datetime.strptime(self.day, "%Y-%m-%d").weekday() == 4
            self.missing_release = self.day
            self.hours = 0
            self.alpha = 0.0
        else:
            self.prepare(bar)
            self.prices.append(price)
        self.last, self.next = bar, following(bar)
        if bar.endswith("19:00"):
            if self.opening is not None:
                self.daily.append(move(self.opening, price))
                result = None
                if self.event_price is not None:
                    result = move(self.event_price, price) / (self.sigma * math.sqrt(self.hours))
                self.events.append(result)
            self.news.pop(self.day, None)

    def on_bar(self, clock, position):
        bar = stamp(clock.get("next_bar"))
        if not bar or bar != self.next:
            return None
        self.prepare(bar)
        # Thursday's last tick releases news tradable from Friday 08:00.
        # Keep this target through the close. Recompute for Monday at Friday 19:00.
        if self.model in ("blend","friday") and self.friday:
            if self.negative_after_close:
                return FRIDAY_SHORT
            # Missing feed data is not a confirmed absence.
            return 0 if self.missing_release == self.day else (MAX_LOTS if self.model == "blend" else 3)
        # Three trading days ago and a two-day move ending 30 hours ago.
        daily = -math.tanh(self.daily[0] / 70) if len(self.daily) == 3 else 0
        hourly = -math.tanh(move(self.prices[-55], self.prices[-31]) / 120) if len(self.prices) >= 55 else 0
        if self.model in ("conditional", "friday", "blend"):
            # daily reverses sign, so daily < 0 means prices rose three days ago.
            if daily < 0:
                directional = .50 * max(-3, min(1, self.weighted_demand))
            else:
                directional = 1.6 if daily > 0 and not self.negative_after_close else 0
            cluster = math.copysign(.85, self.energy) if abs(self.energy) >= 2 else 0
            recent = directional + .45*hourly + cluster + .35*self.supply
        else:
            # Frozen comparator for offline tests.
            energy = ENERGY_WEIGHT * self.energy
            if abs(self.energy) >= 2:
                energy += math.copysign(REPEAT_BONUS, self.energy)
            recent = 0.9 * (0.5*(daily + hourly) + energy - 0.20
                            + DEMAND_WEIGHT*(self.demand + 1) + SUPPLY_WEIGHT*self.supply)
            # A down day three sessions ago was most informative without bad
            # physical-demand news after the previous close.
            reversal = -1 if daily < 0 else (2 if daily > 0 and not self.negative_after_close else 0)
            recent += self.reversal_weight * (reversal - recent)
        if self.model == "blend":
            # Symmetric reversal plus a long-only repeated-energy component.
            symmetric = max(-1, min(1, daily + hourly))
            symmetric = min(1, symmetric + int(self.energy >= 2))
            target = max(-WEEKDAY_LOTS, min(WEEKDAY_LOTS, .5*(recent + symmetric)))
            return round(target) if abs(target-position) >= TRADE_BAND else position
        # Historical regime. Later arrivals concentrate the effect into fewer bars.
        pulse = 46 / self.hours**0.72 if self.event_price is not None else 0
        old = (pulse - 4*(self.pressure >= DEMAND_THRESHOLD) + 1.6*daily) / 5
        target = max(-2, min(2, (1-self.alpha)*recent + self.alpha*old))
        return round(target) if abs(target - position) >= TRADE_BAND else position


def history():
    with (ROOT / "prices_hourly.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    news = defaultdict(list)
    with (ROOT / "news.csv").open(newline="") as f:
        for item in csv.DictReader(f):
            news[item["tradable_from_bar"]].append(item)
    return rows, news


def seed(rows, news):
    recent = rows[-12*(LOOKBACK+7):]
    bot = Strategy(float(recent[0]["open"]))
    for row in recent:
        bar = row["timestamp"]
        for item in news.get(bar, ()):
            bot.on_headline(item)
        bot.close(bar, float(row["close"]))
    return bot


class QualifierClient(Client):
    """Keep the signed HTTP connection available between infrequent orders."""
    def __init__(self, url, key):
        pool = httpx.Client(base_url=url.rstrip("/"), timeout=5,
                            limits=httpx.Limits(keepalive_expiry=120))
        super().__init__(url, key, retries=0, http=pool)
        self.timer = None
        self.last_http = time.monotonic()

    def request(self, *args, **kwargs):
        value = super().request(*args, **kwargs)
        self.last_http = time.monotonic()
        return value

    def warm(self):
        try:
            self.position()
            print("Position checked before start", flush=True)
        except APIError as exc:
            print(f"Warm-up HTTP {exc.status}", flush=True)

    def schedule_warmup(self):
        try:
            remaining = self.market().get("starts_in")
        except APIError:
            return
        if remaining and float(remaining) > 6:
            self.timer = Timer(float(remaining)-4, self.warm)
            self.timer.daemon = True
            self.timer.start()

    def close(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer.join()
        self.http.close()


def trade_stream(c, bot):
    pos = last_step = None
    if isinstance(c, QualifierClient):
        c.schedule_warmup()
    print("connected, waiting for the session ...", flush=True)
    for msg in c.stream():
        kind = msg.get("type")
        if kind == "finished" or (kind in ("snapshot", "hello") and msg.get("state") == "finished"):
            print("session over, equity", c.account().get("equity"))
            break
        if kind in ("snapshot", "hello"):
            pos = None
        if kind not in ("snapshot", "tick"):
            continue
        for n in msg.get("news") or []:
            if isinstance(n, dict):
                bot.on_headline(n)
        try:
            if kind == "snapshot":
                pos = c.position()
                print(f"Snapshot {msg.get('state')}, position {pos}, model {bot.model}", flush=True)
                continue
            step = msg.get("step")
            if isinstance(step, int):
                if last_step is not None and step <= last_step:
                    continue
                last_step = step
            clock = msg.get("qualifier") or {}
            bar = stamp(clock.get("bar")) or bot.next
            if not bar or bar <= bot.last:
                continue
            try:
                mid = float(msg.get("mid") or 0)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(mid) or mid <= 0:
                continue
            if bar.endswith("19:00") and not isinstance(msg.get("news"), list):
                bot.missing_release = following(bar)[:10]
            bot.close(bar, mid)
            if msg.get("recovered") or not clock.get("bar") or not clock.get("next_bar") or msg.get("state") in ("finished", "paused"):
                continue
            # Trust an explicit next session date at a normal close. Real gaps
            # in closed bars still invalidate lagged price features.
            announced = stamp(clock["next_bar"])
            if bar.endswith("19:00") and announced.endswith("08:00") and announced > bar:
                bot.next = announced
            if pos is None:
                pos = c.position()
            want = bot.on_bar(clock, pos)
            if want is None or want == pos:
                # Reconcile idle positions between ticks without delaying an order.
                if isinstance(c, QualifierClient) and time.monotonic()-c.last_http > 15:
                    pos = c.position()
                continue
            # One request on the half-second critical path. Reconcile uncertain fills.
            qty = abs(want-pos)
            if qty > 5:
                print("External position exceeds one clip, reconciling in stages", flush=True)
                qty = 5
            side = "buy" if want > pos else "sell"
            result = c.order(side, qty)
            if result.get("filled") == qty:
                pos += qty if side == "buy" else -qty
            else:
                pos = c.position()
            print(f"{bot.next} {side} {qty}, now {pos:+d} lots, model {bot.model}", flush=True)
        except Unauthorized:
            raise
        except APIError as exc:
            pos = None
            print(f"HTTP {exc.status}, checking position on the next live tick", flush=True)


def run(url: str, key: str) -> None:
    rows, news = history()
    bot = seed(rows, news)
    for n in news.get(bot.next, ()):
        bot.on_headline(n)
    with QualifierClient(url, key) as c:
        trade_stream(c, bot)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python3 my_bot.py <server url> [bot key]")
    run(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else getpass("Bot key: "))
