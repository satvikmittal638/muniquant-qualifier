"""Offline strategy and execution checks. Never opens a network connection."""
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import my_bot as bot
from backtest import START, history, replay

SIGNAL = dict(category="PRODUCTION", sentiment="positive", window="pre_open",
              strength="0.60", tradable_from_bar="2026-12-28 08:00")


class Tests(unittest.TestCase):
    def test_news_filter(self):
        self.assertTrue(bot.on_headline(SIGNAL))
        for change in (dict(window="after_close"), dict(category="MACRO"),
                       dict(sentiment="negative"), dict(strength=0.599), dict(strength="bad")):
            self.assertFalse(bot.on_headline({**SIGNAL, **change}))
        self.assertFalse(bot.on_headline({}))

    def test_missing_duplicate_and_recovered(self):
        s = bot.Strategy()
        self.assertIsNone(s.on_bar({}, START))
        self.assertIsNone(s.on_bar(dict(step=11, mid=1600, recovered=True, news=[SIGNAL]), START))
        live = dict(step=12, mid=1600, qualifier={"bar": "2026-12-28 08:00",
                                                "next_bar": "2026-12-28 09:00"})
        self.assertEqual(s.on_bar(live, START), -5)
        self.assertIsNone(s.on_bar(live, START))
        live.update(step=23, qualifier={"bar": "2026-12-28 19:00", "next_bar": "2026-12-29 08:00"})
        self.assertEqual(s.on_bar(live, START), 0)

    def test_lot_limits(self):
        s = bot.Strategy()
        self.assertEqual(s.lots(1600, START), -5)
        self.assertEqual(s.lots(1600, 1000), 0)
        s.variance = 60**2
        self.assertEqual(s.lots(1600, START), -2)

    def test_guard(self):
        c = Mock()
        c.http.get.return_value = Mock(status_code=200, content=b"different market")
        with self.assertRaises(SystemExit):
            bot.check_history(c)
        c.order.assert_not_called()

    def test_live_path_matches_replay_after_lost_reply(self):
        bars, news = history()
        result = replay(bars, news, 1396, 1566)
        first = 1396 * 12
        s = bot.Strategy()
        s.previous = float(bars[first - 720]["open"])
        for row in bars[first - 720:first]:
            s.close_bar(float(row["close"]), row["timestamp"].endswith("19:00"))
        pos, equity, orders, trades = 0, START, 0, 0

        def account():
            return dict(bot=dict(position=pos, active=True), position=pos, equity=equity,
                        completed_trades=trades)

        def order(side, qty):
            nonlocal pos, equity, orders, trades
            self.assertTrue(1 <= qty <= 5)
            pos += qty if side == "buy" else -qty
            self.assertTrue(-5 <= pos <= 0)
            equity -= bot.COST * mid * qty * bot.LOT_T
            trades += pos == 0
            orders += 1
            if orders == 1:
                raise bot.APIError(0, "lost reply")

        def feed():
            nonlocal equity, mid
            yield dict(type="snapshot", total_steps=2040, state="ready", qualifier={"session": 1},
                       news=news.get(bars[first]["timestamp"]))
            for i in range(first, len(bars)):
                row = bars[i]
                mid = float(row["close"])
                equity += pos * bot.LOT_T * (mid - float(row["open"]))
                next_bar = bars[i+1]["timestamp"] if i+1 < len(bars) else None
                yield dict(type="tick", step=i-first, mid=mid, news=news.get(next_bar),
                           qualifier=dict(bar=row["timestamp"], next_bar=next_bar), state="running")
            if pos:
                order("buy", -pos)
            yield dict(type="finished")

        mid = None
        with patch.object(bot, "Client") as client, patch.object(bot, "seeded_strategy", return_value=s), \
                patch.object(bot, "check_history"), redirect_stdout(io.StringIO()):
            c = client.return_value.__enter__.return_value
            c.account, c.order, c.stream = account, order, feed
            bot.run(bot.SERVER, "test")
        self.assertEqual(trades, result["count"])
        self.assertAlmostEqual(equity / START - 1, result["ret"], places=10)


if __name__ == "__main__":
    unittest.main()
