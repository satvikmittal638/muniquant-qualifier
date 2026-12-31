"""Inventory and physical-demand policy. All timestamps refer to game time."""

from harness.clock import next_bar

RULE = "inventory_chain"
LIMIT = 2
USE_EXAMPLES = False


def prior_warning(events):
    return any(
        e.get("category") == "INVENTORIES"
        and e.get("window") == "intraday"
        and e.get("sentiment") == "positive"
        for e in events
    )


def opening(events, warning):
    # Absence is informative only within an available, non-empty opening batch.
    if not events:
        return 0
    morning = evening = False
    demand = 0
    for e in events:
        cat, window, s = e["category"], e["window"], e["sentiment"]
        if window not in ("pre_open", "after_close") or s not in ("positive", "negative"):
            raise ValueError("Unexpected opening news")
        if cat == "INVENTORIES":
            morning |= window == "pre_open" and s == "negative"
            evening |= window == "after_close" and s == "positive"
        if cat == "PHYSICAL_DEMAND":
            demand += 1 if s == "positive" else -1
    core = 1 if morning else -1
    raw = core + int(evening) - ((demand > 0) - (demand < 0))
    return max(-LIMIT, min(0 if warning else LIMIT, raw))


class Policy:
    """Each tick closes the current bar and carries news for the following bar."""

    def __init__(self, first, initial, previous):
        self.bar = first
        self.step = -1
        self.warning = False
        self.target = self.receive(initial, previous)

    def receive(self, events, previous):
        if any(
            e.get("tradable_from_bar") != self.bar
            or e.get("sentiment") not in ("positive", "negative")
            or not e.get("category")
            for e in events
        ):
            raise ValueError("Malformed or mistimed headline")
        if self.bar.endswith("08:00"):
            self.warning = False
            return opening(events, previous)
        self.warning |= prior_warning(events)
        return self.target

    def tick(self, msg):
        step = msg["step"]
        if step <= self.step:
            return None
        if step != self.step + 1:
            raise ValueError("Gap in tick stream")
        clock = msg.get("qualifier") or {}
        if clock.get("bar", self.bar) != self.bar:
            raise ValueError("Clock drift")
        self.step = step
        if step == 2039 or msg.get("finished"):
            return None
        self.bar = next_bar(self.bar)
        if clock.get("next_bar", self.bar) != self.bar:
            raise ValueError("Wrong next bar")
        if not isinstance(msg.get("news"), list):
            raise ValueError("No verifiable news batch")
        self.target = self.receive(msg["news"], self.warning)
        return self.target
