"""Offline tests. No key, socket or live account required."""
import unittest
from unittest.mock import Mock
from datetime import date
from unittest.mock import patch

import backtest
import my_bot as bot


class ReplayTests(unittest.TestCase):
    def test_live_matches_replay(self):
        for build, clips in [(bot.Strategy, 1), (bot.live_strategy, 1), (bot.live_strategy, 2)]:
            with self.subTest(builder=build, clips=clips):
                self.compare_feed(build, clips)

    def compare_feed(self, build, clips):
        rows = list(bot.history())
        target = backtest.replay(build(), rows, clips=clips)
        # The last 170 days also start on Monday.
        start = len(rows) - bot.TOTAL_STEPS
        first = date.fromisoformat(rows[start][0][:10])
        self.assertEqual(first.weekday(), 0)
        strategy = build()
        backtest.replay(strategy, rows[:start])
        feed = bot.Feed(strategy, rows[start][1])
        with patch.object(bot, 'FIRST_DAY', first):
            self.assertIsNone(feed.process(dict(type="snapshot", news=rows[start][3])))
            pos = 0
            # The opening snapshot cannot place an order.
            self.assertEqual(target[start], pos)
            for step in range(bot.TOTAL_STEPS - 1):
                i = start + step
                msg = dict(type="tick", step=step, mid=rows[i][2], news=rows[i+1][3],
                           qualifier=dict(bar=rows[i][0], next_bar=rows[i+1][0]))
                lots = feed.process(msg)
                self.assertIsNotNone(lots)
                pos += max(-5*clips, min(5*clips, lots - pos))
                self.assertEqual(target[i+1], pos, rows[i+1][0])
                self.assertIsNone(feed.process(msg))  # duplicates

    def test_signals(self):
        s = bot.Strategy()
        d = bot.Day()
        self.assertEqual(s.on_bar(1, 8, d), -5)
        d.supply = True
        self.assertEqual(s.on_bar(1, 8, d), 1)
        self.assertGreater(s.on_bar(2, 16, d), 0)
        d.analyst = 17
        self.assertGreater(s.on_bar(2, 16, d), 0)
        self.assertLess(s.on_bar(2, 17, d), 0)
        self.assertEqual(s.on_bar(3, 8, d), 0)

    def test_recovery(self):
        f = bot.Feed(bot.Strategy(), 1798)
        self.assertIsNone(f.process({}))
        self.assertIsNone(f.process(dict(type="tick", recovered=True, step=0, mid=1800)))
        self.assertIsNone(f.process(dict(type="tick", step=1, mid=1801, news=[{}])))
        self.assertEqual(len(f.moves), 2)
        self.assertIsNone(f.process(dict(type="tick", step=3, mid=None)))
        self.assertFalse(f.complete)

    def test_missing_prices_do_not_flatten_tuesday(self):
        f = bot.Feed(bot.live_strategy(), 1798)
        f.days["2026-12-29"] = bot.Day(supply=False)
        want = f.process(dict(type="tick", step=14, mid=1810,
                             qualifier=dict(bar="2026-12-29 10:00", next_bar="2026-12-29 11:00")))
        self.assertFalse(f.complete)
        self.assertEqual(want, -5)
        self.assertEqual(len(f.strategy.samples), 0)

    def test_clock_verifies_stale_or_missing_stamp(self):
        c = Mock()
        clock = bot.ServerClock()
        c.market.return_value = dict(state="running", step=23)
        self.assertTrue(clock.current(c, dict(step=23)))
        clock.offset = 0
        with patch.object(bot.time, 'monotonic', return_value=80):
            self.assertFalse(clock.current(c, dict(step=22, ts=70)))
            self.assertTrue(clock.current(c, dict(step=23, ts=70)))

    def test_clip_budget(self):
        c, clock = Mock(), Mock()
        msg = dict(step=34, qualifier=dict(next_bar="2026-12-30 19:00"))
        clock.current.return_value = True
        c.order.side_effect = lambda side, qty: dict(filled=qty, fills=[dict(step=34)])
        for age, expected in [(0.27,-5),(0.48,-3),(None,-3)]:
            clock.age.return_value = age
            with patch('builtins.print'):
                self.assertEqual(bot.execute(c,msg,2,-5,clock,bot.deque()),expected)
        self.assertEqual([x.args for x in c.order.call_args_list],
                         [('sell',5),('sell',2),('sell',5),('sell',5)])
        clock.current.return_value = False
        with patch('builtins.print'):
            self.assertEqual(bot.execute(c,msg,2,-5,clock,bot.deque()),2)
        self.assertEqual(c.order.call_count,4)

    def test_stream_timeout_and_resync(self):
        c, clock = Mock(), Mock()
        clock.current.return_value = True
        clock.age.return_value = 0.1
        account=dict(bot=dict(active=True,position=0),equity=1_000_000)
        c.account.return_value = account
        c.news.return_value = [dict(tradable_from_bar="2026-12-29 08:00",category="MACRO")]
        c.order.side_effect = [bot.APIError(0,"timeout"),dict(filled=5)]
        def tick(step):
            h=step-12+8
            return dict(type="tick",step=step,mid=1800,qualifier={
                 "bar":f"2026-12-29 {h:02}:00", "next_bar":f"2026-12-29 {h+1:02}:00"})
        c.stream.return_value = [dict(type="snapshot",state="running"),tick(14),tick(15),
                                 dict(type="finished")]
        with patch('builtins.print'):
            bot.trade_stream(c,bot.Feed(bot.live_strategy(),1798),account,clock)
        self.assertEqual(c.order.call_count,2)
        self.assertEqual(c.order.call_args.args,("sell",5))
        self.assertEqual(c.account.call_count,2)

    def test_summary_after_reset(self):
        c=Mock()
        c.market.return_value={"state":"ready"}
        self.assertIn("reset",bot.session_summary(c))
        c.account.assert_not_called()

    def test_summary_uses_completed_trades(self):
        c=Mock()
        c.market.return_value={"state":"finished"}
        c.account.return_value={"trades":190,"completed_trades":86,"position":0,"equity":1032392.75}
        self.assertIn("completed trades 86",bot.session_summary(c))

    def test_trade_accounting(self):
        bars = [("x", 100, 101, []), ("y", 101, 100, [])]
        ret, trades, hit, *_ = backtest.metrics(bars, [1, -1])
        self.assertEqual(trades, 2)
        self.assertEqual(hit, 100)
        self.assertAlmostEqual(ret, (50 - 402 * 25 * .00025) / 10000)


if __name__ == "__main__":
    unittest.main()
