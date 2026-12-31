"""Offline signal only. No network adapter and no credential access."""

from collections import Counter

from challenges.challenge_04.bot.policy import Policy as Clock
from challenges.challenge_04.bot.policy import prior_warning


def signals(events, previous):
    if not events:
        return 0, 0
    counts = Counter()
    seen = set()
    for e in events:
        cat, w, s = e["category"], e["window"], e["sentiment"]
        if w not in ("pre_open", "after_close") or s not in ("positive", "negative"):
            raise ValueError("Unexpected news window or direction")
        counts[cat, w] += 1 if s == "positive" else -1
        if cat == "INVENTORIES":
            seen.add((w, s))

    def direction(cat, window=None):
        v = counts[cat, window] if window else counts[cat, "pre_open"] + counts[cat, "after_close"]
        return (v > 0) - (v < 0)

    pair = sum(("pre_open", s) in seen for s in ("positive", "negative")) - 1
    core = pair + 2 * int(("after_close", "positive") in seen) - int(previous)
    energy = direction("ENERGY_COSTS") * (
        direction("TRADE_POLICY", "pre_open") + direction("GEOPOLITICS", "after_close")
    )
    policy = direction("GEOPOLITICS") * direction("TRADE_POLICY") + (energy > 0) - (energy < 0)
    raw = core + policy - int(pair == 1 and policy < 0)
    return raw, direction("PHYSICAL_DEMAND", "pre_open")


class OfflinePolicy(Clock):
    def __init__(self, first, initial, previous, end_hour=14):
        if end_hour not in (14, 16):
            raise ValueError("Unsupported cutoff")
        self.end_hour = end_hour
        super().__init__(first, initial, previous)

    def receive(self, events, previous):
        if any(
            e.get("tradable_from_bar") != self.bar
            or e.get("sentiment") not in ("positive", "negative")
            or not e.get("category")
            for e in events
        ):
            raise ValueError("Missing, malformed or mistimed news")
        hour = int(self.bar[-5:-3])
        if hour == 8:
            self.warning = False
            self.raw, self.demand = signals(events, previous)
        else:
            if any(e.get("window") != "intraday" for e in events):
                raise ValueError("Unexpected batch")
            self.warning |= prior_warning(events)
        return max(-2, min(2, self.raw - self.demand * (hour < self.end_hour)))
