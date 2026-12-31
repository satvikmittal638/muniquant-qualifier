"""One incremental feature builder for training, online scoring and replay."""

from collections import defaultdict, deque
from datetime import datetime
from decimal import Decimal

import numpy as np
import pandas as pd

from .clock import grouped, stamp


class FeatureState:
    def __init__(self, initial):
        self.prices = [initial]
        self.returns = []
        self.hourly = defaultdict(lambda: deque(maxlen=60))
        self.volumes = defaultdict(lambda: deque(maxlen=60))
        self.recent = deque(maxlen=12)
        self.last_seen = {}
        self.open_move = 0
        self.prev = {}
        self.variance = 1.0

    def decision(self, bar, events):
        hour = int(bar[11:13])
        i = len(self.returns)
        row = dict(
            hour=hour,
            weekday=datetime.fromisoformat(bar).weekday(),
            count=len(events),
            prior=self.returns[-1] if i else 0,
            prior_hour=self.prev.get("hour", -1),
            prior_news=self.prev.get("net", 0),
            prior_count=self.prev.get("count", 0),
            opening=self.open_move if hour != 8 else 0,
        )
        totals = defaultdict(Decimal)
        topics = defaultdict(Decimal)
        for e in events:
            if e["tradable_from_bar"] != bar:
                raise ValueError("Ineligible headline")
            sign = 1 if e["sentiment"] == "positive" else -1
            topic = e["category"]
            strength = sign * Decimal(str(e["strength"]))
            totals[e["window"]] += strength
            topics[topic] += strength
            row["flag:" + ":".join([topic, str(sign), e["window"]])] = 1
            if len(events) == 1:
                row["single"] = sign
                row["fresh"] = int(i - self.last_seen.get((topic, sign), -100) > 12)
            self.last_seen[topic, sign] = i
        row.update(
            after=float(totals["after_close"]),
            pre=float(totals["pre_open"]),
            net=float(sum(topics.values())),
        )
        news = {"news:" + k: float(v) for k, v in topics.items()}
        row.update(news)
        for lag in (1, 2, 3, 6):
            if len(self.recent) >= lag:
                row.update({f"lag{lag}:" + k: v for k, v in self.recent[-lag].items()})
        self.recent.append(news)
        prices = self.prices
        for k in (2, 3, 5, 60):
            row[f"mom{k}"] = 10000 * (prices[-1] / prices[-1 - k] - 1) if i >= k else 0
        if i >= 26:
            window = prices[-26:-2]
            hi, lo = max(window), min(window)
            prev_break = int(prices[-2] > hi) - int(prices[-2] < lo)
            row["failure"] = -prev_break if lo <= prices[-1] <= hi else 0
            prior = prices[-25:-1]
            row["breakout"] = int(prices[-1] > max(prior)) - int(prices[-1] < min(prior))
            row["quiet"] = float(np.std(self.returns[-13:-1]))
        same = self.hourly[hour]
        row["same"] = sum(list(same)[-5:]) / 5 if len(same) >= 5 else 0
        row["loud"] = self.prev.get("loud_next", 0)
        scale = np.std(same) if len(same) == 60 else np.std(self.returns[-720:]) if i else 1.0
        self.scale = max(5.0, scale)
        row["risk"] = max(5.0, self.scale * self.variance**0.5)
        self.prev = row.copy()
        return row

    def close(self, mid, volume):
        hour = self.prev["hour"]
        r = 10000 * (mid / self.prices[-1] - 1)
        if hour == 8:
            self.open_move = r
        self.prices.append(mid)
        self.returns.append(r)
        self.hourly[hour].append(r)
        past = self.volumes[hour]
        self.prev["loud_next"] = int(len(past) == 60 and volume > np.quantile(past, 0.9))
        past.append(volume)
        self.variance = 0.96 * self.variance + 0.04 * (r / self.scale) ** 2


def build(history):
    events = grouped(history.news)
    state = FeatureState(float(history.bars.open.iloc[0]))
    rows = []
    for bar in history.bars.itertuples():
        when = stamp(bar.Index)
        rows.append(state.decision(when, events.get(when, ())))
        state.close(float(bar.close), bar.volume_lots)
    table = pd.DataFrame(rows, index=history.bars.index).fillna(0.0)
    for name in ("failure", "quiet", "breakout", "single", "fresh"):
        if name not in table:
            table[name] = 0
    return table


def label(bars, horizon):
    return (bars.close.shift(1 - horizon) / bars.open - 1).to_numpy() * 10000
