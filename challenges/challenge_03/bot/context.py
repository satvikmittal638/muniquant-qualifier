"""One opening vote based on the mix of headlines, with a prior-volatility cap."""

from statistics import stdev

from .news import RULE as PREVIOUS
from .news import NewsPolicy

RULE = "news_context"
STRENGTH = 0.50
VOL_BP = 60


def opening_vote(batch):
    pre = [e for e in batch if e["window"] == "pre_open"]
    after = [e for e in batch if e["window"] == "after_close"]
    if not pre or not after:
        return 0
    geo = sum(e["category"] == "GEOPOLITICS" for e in pre)
    production = [
        e for e in after if e["category"] == "PRODUCTION" and e["sentiment"] == "positive"
    ]
    if geo >= 2:
        return int(not production)
    strength = round(sum(float(e["strength"]) for e in production), 6)
    return -int(strength >= STRENGTH)


class ContextPolicy(NewsPolicy):
    def start_day(self, news):
        super().start_day(news)
        self.context = opening_vote(news)
        self.cap = 1 if stdev(self.ret) > VOL_BP else 2

    def on_bar(self, msg):
        pred = super().on_bar(msg)
        if pred is not None:
            vote = 0 if self.bar.endswith("08:00") else self.context
            pred[RULE] = max(-self.cap, min(self.cap, pred[PREVIOUS] + vote))
        return pred
