"""Forecast one day at a time from news available at each opening price."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

FEE_BP = 2.5
MAX_LOTS = 5
TONNES = 25
HOUR_SD = (50, 42, 38, 36, 30, 31, 41, 43, 38, 37, 37, 42)
HALF_LIFE = 36
DECAY = 0.5 ** (1 / HALF_LIFE)
# Expected hourly moves in basis points, rounded from the discovery sample.
TUE_NO_POSITIVE = 13.5
TUE_POSITIVE = -3.5
MACRO = 13.5
RISK = 0.00115


def update_variance(level: float, hour: int, start: float, end: float) -> float:
    z = 10000 * math.log(end / start) / HOUR_SD[hour - 8]
    return DECAY * level + (1 - DECAY) * min(25, z * z)


def best_position(means, hour, scale, held):
    """Optimize the known remaining signals, assuming no more news and a flat close.

    Each action pays for its actual turnover. A quadratic risk penalty makes
    larger trades worth taking only for a larger expected move or lower risk.
    Replan on new information. Never require two clips in the same bar.
    """
    lots = range(-MAX_LOTS, MAX_LOTS + 1)
    future = {q: -FEE_BP * abs(q) for q in lots}
    for offset in reversed(range(len(means))):
        mu = means[offset]
        penalty = RISK * scale * (HOUR_SD[hour - 8 + offset] ** 2 + mu ** 2)
        score = {q: q * mu - penalty * q ** 2 + future[q] for q in lots}
        if offset == 0:
            return max((q for q in lots if abs(q - held) <= 5),
                       key=lambda q: (score[q] - FEE_BP * abs(q - held), -abs(q - held), -abs(q)))
        future = {before: max(score[q] - FEE_BP * abs(q - before)
                              for q in lots if abs(q - before) <= 5)
                  for before in lots}


@dataclass
class Strategy:
    inventory_bp: float = 0.0
    macro_bp: float = MACRO
    tuesdays: bool = True
    day: str = ''
    base: float = 0.
    inventory_end: int = 0
    scale: float = 1.
    seen: set = field(default_factory=set)

    def target(self, bar, weekday, news, variance, price, held, *, complete=True):
        """bar is the next bar. Only infer absence from a complete opening batch."""
        date, hour = bar[:10], int(bar[11:13])
        if date != self.day:
            self.day, self.base, self.inventory_end = date, 0., 0
            self.seen.clear()
            self.scale = max(.45, min(3., .9 * variance + .1)) * price / 3000
        for n in news:
            when = (n.get('tradable_from_bar') or '')[:16]
            if when[:10] == date and when <= bar and n.get('sentiment') == 'positive':
                self.seen.add((when, n.get('window'), n.get('category')))
        if self.tuesdays and weekday == 'Tue' and hour == 8 and complete:
            geo = (bar, 'after_close', 'GEOPOLITICS') in self.seen
            self.base = TUE_POSITIVE if geo else TUE_NO_POSITIVE
        macro = (bar, 'intraday', 'MACRO') in self.seen
        if (bar, 'intraday', 'INVENTORIES') in self.seen:
            self.inventory_end = hour + 3
        if not (self.base or macro or (self.inventory_bp and self.inventory_end > hour)):
            return 0
        means = [self.base + (self.inventory_bp if t < self.inventory_end else 0)
                 for t in range(hour, 20)]
        if macro:
            means[0] += self.macro_bp
        return best_position(means, hour, self.scale, held)
