import math
from collections import deque

from .common import MARKET


class Pacer:
    def __init__(self, rules=MARKET):
        self.cap = rules["max_actions_per_sec"]
        self.normal = max(1, self.cap - rules.get("reserve", 1))
        self.sent = deque()

    def allow(self, now, emergency=False):
        while self.sent and self.sent[0] <= now - 1:
            self.sent.popleft()
        if len(self.sent) >= (self.cap if emergency else self.normal):
            return False
        self.sent.append(now)
        return True


def capacity(equity, price, rules=MARKET, fraction=1.0):
    gross = min(abs(fraction), rules["gross_cap"]) * equity
    return max(0, min(rules["position_limit"], math.floor(gross / (price * rules["lot"]))))


def clip_order(position, target, rules=MARKET):
    delta = target - position
    return max(-rules["max_clip"], min(rules["max_clip"], delta))


def limited_target(position, requested, equity, price, rules=MARKET):
    limit = capacity(equity, price, rules)
    # A price change may have pushed an existing position over the cap.
    return min(max(limit, position), max(min(-limit, position), requested))
