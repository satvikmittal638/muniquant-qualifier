"""Opening consensus plus a conditional calendar signal scored on completed days."""

from collections import deque
from datetime import datetime
from math import sqrt
from statistics import mean, median, stdev

from .context import ContextPolicy

RULE = "adaptive_open_volume"
WINDOW = 120
MIN_SCORE = 3.0


def weekday_signal(when, events):
    weekday = datetime.fromisoformat(when).weekday()
    if weekday == 1:
        present = any(
            e["category"] == "PRODUCTION"
            and e["window"] == "after_close"
            and e["sentiment"] == "positive"
            for e in events
        )
        return -1 if present else 1
    if weekday == 2:
        present = any(
            e["category"] == "GEOPOLITICS"
            and e["window"] == "pre_open"
            and e["sentiment"] == "negative"
            for e in events
        )
        return 1 if present else -1
    return 0


def performance(signal, start, end):
    return signal * 10000 * (end / start - 1) - 5 * abs(signal)


def warm(history):
    from harness.clock import grouped, stamp

    b = history.bars.iloc[-12 * WINDOW :]
    if len(b) != 12 * WINDOW or b.index[0].hour != 8 or b.index[-1].hour != 19:
        raise ValueError("Expected a full window of completed days")
    n = history.news
    batches = grouped(n[(n.tradable_from_bar >= b.index[0]) & (n.tradable_from_bar <= b.index[-1])])
    out = []
    for i in range(0, len(b), 12):
        t = stamp(b.index[i])
        w = weekday_signal(t, batches.get(t, []))
        out.append(performance(w, b.open.iat[i], b.close.iat[i + 11]))
    return out


class AdaptivePolicy(ContextPolicy):
    def __init__(self, bars, first, initial, scores):
        if len(scores) != WINDOW:
            raise ValueError("Missing weekday calibration")
        self.scores = deque(scores, maxlen=WINDOW)
        volumes = bars.volume_lots.to_numpy()[-240:].reshape(20, 12)
        self.recent_volume = deque(volumes[:, :3].sum(axis=1).tolist(), maxlen=20)
        self.day_open = None
        super().__init__(bars, first, initial)

    def start_day(self, news):
        if self.day_open is not None:
            self.scores.append(performance(self.raw_day, self.day_open, self.price))
        super().start_day(news)
        self.day_open = self.price
        self.opening_volume = []
        self.confirmed = False
        self.raw_day = weekday_signal(self.bar, news)
        std = stdev(self.scores)
        self.score = sqrt(WINDOW) * mean(self.scores) / std if std else 0.0
        self.calendar = self.raw_day if self.score > MIN_SCORE else 0
        signals = {"MACRO": 0, "TRADE_POLICY": 0}
        geo = False
        for event in news:
            name = event["category"]
            if name in signals and event["window"] in ("pre_open", "after_close"):
                signals[name] += {"positive": 1, "negative": -1}[event["sentiment"]]
            if (
                name == "GEOPOLITICS"
                and event["window"] == "after_close"
                and event["sentiment"] == "positive"
            ):
                geo = True
        self.consensus = sum((s > 0) - (s < 0) for s in signals.values())
        self.rare = (int(geo) + self.production) if self.consensus >= 0 else 0
        raw = self.consensus + self.rare + self.calendar
        self.target = max(-self.cap, min(self.cap, raw))

    def on_bar(self, msg):
        if msg["step"] <= self.step:
            return None
        hour = int(self.bar[11:13])
        result = super().on_bar(msg)
        if result is not None:
            if hour in (8, 9, 10):
                self.opening_volume.append(msg.get("volume"))
            if hour == 10:
                valid = all(
                    isinstance(x, (int, float)) and 0 <= x < float("inf")
                    for x in self.opening_volume
                )
                volume = sum(self.opening_volume) if valid else None
                if volume is not None and None not in self.recent_volume:
                    self.confirmed = (
                        volume > median(self.recent_volume)
                        and (self.price - self.day_open) * self.target > 0
                        and abs(self.target) == 1
                        and self.cap == 2
                    )
                    if self.confirmed:
                        self.target *= 2
                self.recent_volume.append(volume)
            result[RULE] = self.target
        return result
