"""Offline feed and order checks. No server requests."""
import io
import tempfile
from pathlib import Path
from backtest import rows
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import my_bot
from backtest import CAPITAL, COST, TONNES, history, replay


def event(window, sign, strength, start="2026-12-30 08:00"):
    return dict(category="ENERGY_COSTS", window=window, sentiment=sign,
                strength=strength, tradable_from_bar=start)


class Feed:
    """Exercise the actual stream loop against the historical hourly feed."""
    def __init__(self, data, offset, recover=False):
        self.bars = data[0][offset*12:(offset + 170)*12]
        self.events = data[1]
        self.pos = self.trades = 0
        self.equity = CAPITAL
        self.recover = recover
        self.recovered = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def account(self):
        return dict(bot=dict(position=self.pos, active=True), equity=self.equity,
                    completed_trades=self.trades)

    def order(self, side, qty):
        assert 0 < qty <= 5 and not self.recovered
        delta = qty if side == "buy" else -qty
        self.equity -= qty * TONNES * self.price * COST
        if self.pos and self.pos * (self.pos + delta) <= 0:
            self.trades += 1
        self.pos += delta
        return dict(filled=qty)

    def stream(self, **kwargs):
        yield {"type": "snapshot", "state": "ready", "round": my_bot.ROUND}
        for i, bar in enumerate(self.bars):
            self.price = float(bar["close"])
            self.equity += self.pos * TONNES * (self.price - float(bar["open"]))
            start = self.bars[i+1]["timestamp"] if i+1 < len(self.bars) else None
            tick = dict(type="tick", step=i, mid=self.price, news=self.events.get(start, []),
                        qualifier={"bar": bar["timestamp"], "next_bar": start})
            if self.recover and i % 60 == 23:
                self.recovered = True
                yield dict(tick, recovered=True, qualifier=None)
                self.recovered = False
            else:
                yield tick
                yield tick
        if self.pos:
            self.order("sell" if self.pos > 0 else "buy", abs(self.pos))
        yield {"type": "finished"}


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = history()

    def test_signals(self):
        an = event("after_close", "negative", .6)
        ap = event("after_close", "positive", .75)
        pp = event("pre_open", "positive", .88)
        for news, lots in [
            ([], 0), ([{}, an, an], -3), ([an, ap], 0), ([pp, pp], 1),
            ([ap, pp], 2), ([ap, pp, an], 1), ([dict(ap, strength=.599)], 0),
            ([dict(an, window="intraday")], 0), ([dict(ap, category="MACRO")], 0),
            ([dict(an, tradable_from_bar="2026-12-31 08:00")], 0),
        ]:
            model = my_bot.Strategy()
            for n in news:
                model.on_headline(n)
            self.assertIsNone(model.on_bar({}, None))
            clock = {"next_bar": "2026-12-30 08:00"}
            self.assertEqual(model.on_bar(clock, 1810), lots)
            self.assertIsNone(model.on_bar(clock, 1811))
            next_lots = -3 if any(n.get("tradable_from_bar") == "2026-12-31 08:00" for n in news) else 0
            self.assertEqual(model.on_bar({"next_bar": "2026-12-31 08:00"}, 1811), next_lots)

    def test_full_feed_agrees_with_replay(self):
        for start in range(36, 1397, 170):
            actual = Feed(self.data, start)
            with patch.object(my_bot, "Client", return_value=actual), redirect_stdout(io.StringIO()):
                my_bot.run(my_bot.SERVER, "offline", my_bot.Strategy())
            expected = replay(self.data, start)
            self.assertAlmostEqual(100 * (actual.equity / CAPITAL - 1), expected["return_pct"])
            self.assertEqual(actual.trades, expected["trades"])
            self.assertGreaterEqual(actual.trades, 8)

    def test_recovery_does_not_trade_stale_bars(self):
        feed = Feed(self.data, 1396, True)
        with patch.object(my_bot, "Client", return_value=feed), redirect_stdout(io.StringIO()):
            my_bot.run(my_bot.SERVER, "offline", my_bot.Strategy())
        self.assertGreaterEqual(feed.trades, 8)
        self.assertEqual(feed.pos, 0)

    def test_clock_skew_and_transient_errors(self):
        feed = Feed(self.data, 1396)
        real_stream, real_order = feed.stream, feed.order
        attempts = []
        def skewed(**kwargs):
            for msg in real_stream(**kwargs):
                if msg["type"] == "tick":
                    msg["ts"] = 1700000000.0 + msg["step"] * .5
                yield msg
        def fail_twice(side, qty):
            attempts.append(qty)
            if len(attempts) < 3:
                raise my_bot.APIError(429, "rate limit")
            return real_order(side, qty)
        feed.stream, feed.order = skewed, fail_twice
        with patch.object(my_bot, "Client", return_value=feed), redirect_stdout(io.StringIO()):
            my_bot.run(my_bot.SERVER, "offline", my_bot.Strategy())
        self.assertEqual(attempts[:3], [attempts[0]] * 3)
        self.assertEqual(feed.trades, 47)

    def test_running_restart(self):
        for mode in ("restored", "failed", "empty"):
            feed = Feed(self.data, 1396)
            feed.pos = -3
            feed.price = 1800.
            def news():
                if mode == "failed":
                    raise my_bot.APIError(503, "unavailable")
                return [event("after_close","negative",.8)] if mode=="restored" else []
            feed.news = news
            feed.stream = lambda **kw: iter([
                dict(type="snapshot", state="running", round=my_bot.ROUND, step=120),
                dict(type="tick", step=121, mid=1800., qualifier={
                    "bar":"2026-12-30 12:00","next_bar":"2026-12-30 13:00"}),
                dict(type="finished")])
            with patch.object(my_bot, "Client", return_value=feed), redirect_stdout(io.StringIO()):
                my_bot.run(my_bot.SERVER, "offline", my_bot.Strategy())
            self.assertEqual(feed.pos, 0 if mode=="empty" else -3)

    def test_unknown_fill_checked_before_retry(self):
        feed = Feed(self.data,1396)
        order = feed.order
        fills = []
        def ambiguous(side,qty):
            result = order(side,qty)
            fills.append(qty)
            if len(fills)==1:
                raise my_bot.APIError(0,"lost response")
            return result
        feed.order = ambiguous
        with patch.object(my_bot,"Client",return_value=feed), redirect_stdout(io.StringIO()):
            my_bot.run(my_bot.SERVER,"offline",my_bot.Strategy())
        expected = replay(self.data,1396)
        self.assertAlmostEqual(100*(feed.equity/CAPITAL-1),expected["return_pct"])

    def test_live_link_c_with_detector(self):
        daily = rows("prices_daily.csv")
        # Independent vectorized reference results, captured before deployment.
        expected_blocks = [
            (8.4080284375,45,.1433955909),(5.0742546875,44,.0935370016),
            (.40136125,43,.0105130859),(4.033208125,40,.0942838468),
            (2.6518128125,35,.0898168925),(6.44100125,46,.1086221790),
            (-.2407271875,53,-.0042090399),(3.73721875,53,.0788045731),
            (2.9370009375,55,.0861927207)]
        with tempfile.TemporaryDirectory() as folder, patch.object(my_bot, "STATE", Path(folder)/"checkpoint.json"):
            for offset in range(36,1397,170):
                model = my_bot.LiveStrategy(daily[:offset])
                feed = Feed(self.data,offset)
                with patch.object(my_bot,"Client",return_value=feed), redirect_stdout(io.StringIO()):
                    my_bot.run(my_bot.SERVER,"offline",model)
                pct,count,sr = expected_blocks[(offset-36)//170]
                self.assertAlmostEqual((feed.equity/CAPITAL-1)*100,pct)
                self.assertEqual(feed.trades,count)
                replayed = replay(self.data,offset,model=my_bot.LiveStrategy(daily[:offset]))
                self.assertAlmostEqual(replayed["hourly_sharpe"],sr)
                restored = my_bot.LiveStrategy.from_file()
                restored.load_checkpoint()
                self.assertEqual(restored.closes,model.closes)
                self.assertEqual(restored.samples,model.samples)
                self.assertAlmostEqual(restored.evidence,model.evidence)

    def test_live_recovered_day_boundaries(self):
        model = my_bot.LiveStrategy.from_file()
        model.on_headline(event("after_close","negative",0.8))
        model.absorb(dict(step=11,mid=1800.0))
        model.absorb(dict(step=23,mid=1810.0))
        model.absorb(dict(step=23,mid=1815.0))
        self.assertEqual(model.samples,1)
        self.assertEqual(model.closes[-2:],[1800.,1810.])
        self.assertEqual(model.day,"2026-12-30")
        self.assertEqual(model.target,-3)

    def test_live_first_monday(self):
        model = my_bot.LiveStrategy.from_file()
        self.assertEqual(model.on_bar(dict(bar="2026-12-28 08:00",next_bar="2026-12-28 09:00"),1820.),0)
        self.assertEqual(model.closes[-1],1809.5)

    def test_wrong_session(self):
        feed = Feed(self.data, 1396)
        feed.stream = lambda **kw: iter([dict(type="snapshot", round="another")])
        with patch.object(my_bot, "Client", return_value=feed), self.assertRaises(SystemExit):
            my_bot.run(my_bot.SERVER, "offline", my_bot.Strategy())


if __name__ == "__main__":
    unittest.main()
