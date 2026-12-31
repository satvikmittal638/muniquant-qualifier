"""Challenge 4 research challenger. One complete opening batch per game day."""

from collections import Counter

from challenges.challenge_04.bot.policy import Policy as BasePolicy
from challenges.challenge_04.bot.policy import prior_warning

RULE = "strong.capped"
LIMIT = 2


def opening(events, warning):
    if not events:
        return 0
    signs = Counter()
    inv = set()
    for e in events:
        k, w, s = e["category"], e["window"], e["sentiment"]
        if w not in ("pre_open", "after_close") or s not in ("positive", "negative"):
            raise ValueError("Invalid opening headline")
        signs[k, w] += 1 if s == "positive" else -1
        if k == "INVENTORIES":
            inv.add((w, s))

    def direction(k, windows=("pre_open", "after_close")):
        value = sum(signs[k, w] for w in windows)
        return (value > 0) - (value < 0)

    score = sum(("pre_open", label) in inv for label in ("positive", "negative")) - 1
    score += 2 * int(("after_close", "positive") in inv) - int(warning)
    score += direction("GEOPOLITICS") * direction("TRADE_POLICY")
    energy = direction("ENERGY_COSTS") * (
        direction("TRADE_POLICY", ("pre_open",)) + direction("GEOPOLITICS", ("after_close",))
    )
    score += (energy > 0) - (energy < 0)
    return max(-LIMIT, min(LIMIT, score))


class Policy(BasePolicy):
    """Reuse the original daily clock, duplicate and gap checks."""

    def receive(self, events, previous):
        if any(
            e.get("tradable_from_bar") != self.bar
            or not e.get("category")
            or e.get("sentiment") not in ("positive", "negative")
            for e in events
        ):
            raise ValueError("Malformed or mistimed batch")
        if self.bar.endswith("08:00"):
            self.warning = False
            return opening(events, previous)
        if any(e.get("window") != "intraday" for e in events):
            raise ValueError("Unexpected intraday news")
        self.warning |= prior_warning(events)
        return self.target
