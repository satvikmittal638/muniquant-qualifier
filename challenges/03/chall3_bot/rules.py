"""Incremental policy shared by the offline tape and live broker."""

from collections import deque
from math import sqrt
from statistics import stdev

from harness.clock import next_bar, stamp

PRIMARY = "mix_revert_3_1.5_1"
FINALISTS = (PRIMARY, "staged", "pair_14")
THRESHOLD = 1.5
USE_EXAMPLES = False


def on_headline(events, bar):
    votes = {"MACRO": 0, "TRADE_POLICY": 0}
    for event in events:
        if event.get("tradable_from_bar") != bar:
            raise ValueError("Headline clock mismatch")
        category = event.get("category")
        if category in votes and event.get("window") in ("after_close", "pre_open"):
            votes[category] += {"positive": 1, "negative": -1}[event["sentiment"]]
    m, t = votes.values()
    return (1 if m > 0 else -1) if m * t > 0 else 0


class Policy:
    def __init__(self, bars, first, initial):
        if (
            len(bars) < 120
            or next_bar(stamp(bars.index[-1])) != first
            or not first.endswith("08:00")
        ):
            raise ValueError("History does not lead into session")
        self.opens = deque(bars.open.iloc[::12].tail(3).tolist(), maxlen=4)
        self.ret = deque(((bars.close / bars.open - 1) * 10000).tail(120).tolist(), maxlen=120)
        self.price = float(bars.close.iloc[-1])
        self.step = -1
        self.bar = first
        self.start_day(initial)

    def start_day(self, news):
        self.opens.append(self.price)
        self.pair = on_headline(news, self.bar)
        move = (self.price / (sum(self.opens) / 4) - 1) * 10000
        bound = THRESHOLD * stdev(self.ret) * sqrt(12)
        self.reversal = -1 if move > bound else 1 if move < -bound else 0

    def on_bar(self, msg):
        step = msg["step"]
        if step <= self.step:
            return None
        if step != self.step + 1:
            raise ValueError("Missing step")
        clock = msg.get("qualifier") or {}
        if clock.get("bar") and clock["bar"] != self.bar:
            raise ValueError("Clock mismatch")
        self.step = step
        price = float(msg["mid"])
        self.ret.append((price / self.price - 1) * 10000)
        self.price = price
        if msg.get("finished") or step == 2039:
            return None
        self.bar = next_bar(self.bar)
        if clock.get("next_bar") and clock["next_bar"] != self.bar:
            raise ValueError("Unexpected next bar")
        hour = int(self.bar[11:13])
        if hour == 8:
            self.start_day(msg.get("news", []))
        afternoon = self.pair * int(hour >= 14)
        staged = self.pair * int(hour >= 9) + afternoon
        return {PRIMARY: staged + self.reversal, "staged": staged, "pair_14": afternoon}
