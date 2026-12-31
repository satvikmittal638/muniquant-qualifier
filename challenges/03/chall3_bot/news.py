"""An additive pre-open signal on top of the immutable staged policy."""

from .rules import Policy

RULE = "pre_open_pair"


class NewsPolicy(Policy):
    def start_day(self, news):
        super().start_day(news)  # also checks tradable_from_bar
        macro = 0
        rare = False
        for event in news:
            if event["window"] != "pre_open":
                continue
            if event["category"] == "MACRO":
                macro += {"positive": 1, "negative": -1}[event["sentiment"]]
            elif event["category"] == "PRODUCTION" and event["sentiment"] == "negative":
                rare = True
        self.macro = (macro > 0) - (macro < 0)
        self.production = int(rare)

    def on_bar(self, msg):
        pred = super().on_bar(msg)
        if pred is not None:
            # Clear yesterday at 08:00. Use only opening news, from 09:00 onward.
            extra = 0 if self.bar.endswith("08:00") else self.macro + self.production
            pred[RULE] = max(-2, min(2, pred["staged"] + extra))
        return pred
