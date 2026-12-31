"""Opening-hour rule, one decision per complete eligible news batch."""

from harness.clock import next_bar

RULE = "pair_high"
LIMIT = 1
THRESHOLD = 1000
NORMAL_INVENTORY = 400
WEIGHTS = {"SUPPLY_DISRUPTION": 2, "INVENTORIES": 1}


def opening(events, bar):
    if not bar.endswith("08:00") or not events:
        return 0
    total = -NORMAL_INVENTORY
    for e in events:
        if (
            not isinstance(e, dict)
            or e.get("tradable_from_bar") != bar
            or e.get("window") not in ("after_close", "pre_open")
            or e.get("sentiment") not in ("positive", "negative")
            or not e.get("category")
            or not isinstance(e.get("strength"), (float, int))
            or not 0 <= e["strength"] <= 1
        ):
            return 0
        sign = 1 if e["sentiment"] == "positive" else -1
        total += WEIGHTS.get(e["category"], 0) * sign * round(1000 * e["strength"])
    return int(total >= THRESHOLD) - int(total <= -THRESHOLD)


class Policy:
    def __init__(self, first):
        self.bar = first
        self.step = -1

    def tick(self, msg):
        step = msg.get("step")
        if not isinstance(step, int) or step > 2039 or step > self.step + 1:
            raise ValueError("Tick gap or invalid step")
        if step <= self.step:
            return None
        self.step = step
        q = msg.get("qualifier") or {}
        if q.get("bar", self.bar) != self.bar:
            raise ValueError("Bar mismatch")
        if step == 2039 or msg.get("finished"):
            return None
        self.bar = next_bar(self.bar)
        if q.get("next_bar", self.bar) != self.bar:
            raise ValueError("Next bar mismatch")
        events = msg.get("news")
        if not isinstance(events, list):
            return 0
        return opening(events, self.bar)
