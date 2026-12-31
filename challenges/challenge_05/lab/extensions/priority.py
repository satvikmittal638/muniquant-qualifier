"""Streaming C5 candidate, using completed prices and the next eligible news batch only."""

from collections import deque
from datetime import datetime
from math import isfinite, log, sqrt

from harness.clock import next_bar

from ..data import SRC
from ..policy import opening

NAME = "prefer_quiet50"
LIMIT = 4
WINDOW = 60
MOVE = 0.05
MAX_RMS = 50.0


def history():
    import csv

    with (SRC / "prices_hourly.csv").open() as handle:
        rows = deque(csv.DictReader(handle), maxlen=WINDOW + 1)
    return [float(row["close"]) for row in rows]


class Priority:
    def __init__(self, first, closes, opening_news):
        if len(closes) != WINDOW + 1 or any(not isfinite(p) or p <= 0 for p in closes):
            raise ValueError("Expected 61 known closes")
        self.prices = deque(closes, maxlen=WINDOW + 1)
        self.step = -1
        self.bar = first
        self.expiry = 0
        self.fade = 0
        self.receive(opening_news)

    def receive(self, batch):
        self.inventory = 0
        self.headlines = 0
        if not isinstance(batch, list) or not batch:
            return
        for e in batch:
            if (
                not isinstance(e, dict)
                or not e.get("category")
                or e.get("tradable_from_bar") != self.bar
                or e.get("window") not in ("pre_open", "after_close")
                or e.get("sentiment") not in ("positive", "negative")
                or not isinstance(e.get("strength"), (int, float))
                or not 0 <= e["strength"] <= 1
            ):
                return
        self.inventory = opening([e for e in batch if e["category"] == "INVENTORIES"], self.bar)
        if datetime.fromisoformat(self.bar).weekday() == 3:
            return
        p = list(self.prices)
        rms = sqrt(
            sum((1e4 * log(c / o)) ** 2 for o, c in zip(p[:-1], p[1:], strict=True)) / WINDOW
        )
        if rms > MAX_RMS:
            return
        found = {(e["category"], e["window"], e["sentiment"]) for e in batch}
        score = (
            int(("MACRO", "after_close", "negative") not in found)
            + int(("PHYSICAL_DEMAND", "pre_open", "negative") not in found)
            - int(("INVENTORIES", "after_close", "positive") not in found)
            - int(("TRADE_POLICY", "pre_open", "positive") not in found)
        )
        self.headlines = (score > 0) - (score < 0)

    def tick(self, msg):
        step = msg.get("step")
        if not isinstance(step, int) or step > 2039 or step > self.step + 1:
            raise ValueError("Unexpected tick gap")
        if step <= self.step:
            return None
        clock = msg.get("qualifier") or {}
        if clock.get("bar", self.bar) != self.bar:
            raise ValueError("Wrong closed bar")
        price = msg.get("mid")
        if not isinstance(price, (float, int)) or not isfinite(price) or price <= 0:
            raise ValueError("Bad close")
        self.prices.append(price)
        self.step = step
        if step == 2039 or msg.get("finished"):
            return None
        self.bar = next_bar(self.bar)
        if clock.get("next_bar", self.bar) != self.bar:
            raise ValueError("Wrong next bar")
        if self.bar.endswith("08:00"):
            self.receive(msg.get("news"))
        else:
            self.inventory = 0
        # Expiry advances even while a one-hour inventory signal takes priority.
        idx = step + 1
        if idx >= self.expiry:
            move = price / self.prices[0] - 1
            self.fade = int(move < -MOVE - 1e-12) - int(move > MOVE + 1e-12)
            if self.fade:
                self.expiry = idx + WINDOW
        return LIMIT * self.inventory or self.fade or self.headlines
