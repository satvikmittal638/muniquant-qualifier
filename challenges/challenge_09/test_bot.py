"""Offline parity and failure tests. No credentials or network access required."""
import contextlib
import io
import unittest

from backtest import SESSION, replay, validate
from muniquant_client import Rejected
from my_bot import Strategy, following, history, seed, trade_stream


class Exchange:
    def __init__(self, rows, news, recover=(), refuse=False):
        self.rows = rows
        self.news = news
        self.recover = set(recover)
        self.refuse = refuse
        self.pos = 0
        self.positions = []
        self.orders = []

    def account(self):
        return {"equity": 1_000_000}

    def position(self):
        return self.pos

    def order(self, side, qty):
        assert 0 < qty <= 5 and side in ("buy", "sell")
        assert self.step not in self.recover
        assert not self.orders or self.orders[-1] < self.step
        self.orders.append(self.step)
        if self.refuse:
            self.refuse = False
            raise Rejected(422, "test refusal")
        self.pos += qty if side == "buy" else -qty
        assert -1 <= self.pos <= 4
        return {"filled": qty}

    def stream(self):
        first = self.news[self.rows[0]["timestamp"]]
        yield {"type": "snapshot", "state": "ready", "news": [dict(n, step=-1) for n in first]}
        yield {"type": "status"}
        for self.step, row in enumerate(self.rows):
            self.positions.append(self.pos)
            bar = row["timestamp"]
            nxt = following(bar) if self.step+1 < len(self.rows) else ""
            msg = {"type": "tick", "step": self.step, "mid": float(row["close"]),
                   "news": self.news.get(nxt, [])}
            if self.step in self.recover:
                yield {"type": "hello"}
                msg["recovered"] = True
            else:
                msg["qualifier"] = {"bar": bar, "next_bar": nxt}
            yield msg
            if self.step % 23 == 0:
                yield msg
        yield {"type": "finished"}


class TestBot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.news = history()

    def stream_replay(self, start, **kwargs):
        bot = seed(self.rows[:start], self.news)
        feed = Exchange(self.rows[start:start+SESSION], self.news, **kwargs)
        for n in self.news[bot.next]:
            if n.get("window") == "after_close":
                bot.on_headline(n)
        with contextlib.redirect_stdout(io.StringIO()):
            trade_stream(feed, bot)
        self.assertEqual(bot.last, feed.rows[-1]["timestamp"])
        self.assertEqual(feed.positions[0], 0)
        return feed, bot

    def test_input(self):
        validate(self.rows, self.news)
        self.assertEqual(following("2026-12-18 19:00"), "2026-12-21 08:00")

    def test_stream_matches_all_ten_replays(self):
        for start in range(len(self.rows)%SESSION, len(self.rows), SESSION):
            expected = replay(self.rows,self.news,start)
            feed, _ = self.stream_replay(start)
            self.assertEqual(feed.positions, expected.positions)
            self.assertEqual(len(feed.orders), expected.actions)
            self.assertGreaterEqual(len(expected.trades), 8)

    def test_recovery_and_refusal(self):
        start = len(self.rows)-SESSION
        ref, refbot = self.stream_replay(start)
        gaps = {ref.orders[2], ref.orders[2]+1, 47, 48}
        feed, bot = self.stream_replay(start, recover=gaps, refuse=True)
        self.assertFalse(gaps.intersection(feed.orders))
        self.assertEqual(bot.events, refbot.events)
        self.assertEqual(bot.prices, refbot.prices)
        self.assertEqual(feed.positions[-100:], ref.positions[-100:])

    def test_friday_release_and_exit(self):
        bot=Strategy(2000.)
        bot.next="2026-12-25 08:00"
        clock={"next_bar":bot.next}
        self.assertEqual(bot.on_bar(clock,-1),4)
        bot.missing_release="2026-12-25"
        self.assertEqual(bot.on_bar(clock,-2),0)
        item={"timestamp":"2026-12-24 21:15","window":"after_close","category":"PHYSICAL_DEMAND",
              "sentiment":"negative","strength":.001,"tradable_from_bar":bot.next}
        bot.on_headline(item)
        self.assertEqual(bot.on_bar(clock,2),-1)
        for _ in range(12):
            self.assertEqual(bot.on_bar({"next_bar":bot.next},-1),-1)
            bot.close(bot.next,2000.)
        self.assertEqual(bot.next,"2026-12-28 08:00")
        self.assertEqual(bot.on_bar({"next_bar":bot.next},-1),0)

    def test_demand_and_flat_days(self):
        bot = Strategy(2000.)
        bot.next = "2026-12-24 08:00"
        clock = {"next_bar":bot.next}
        bot.model = "conditional"
        bot.daily.extend([-50,20,10])
        self.assertEqual(bot.on_bar(clock,0),2)
        first = {"category":"PHYSICAL_DEMAND","window":"after_close","sentiment":"negative",
                 "timestamp":"2026-12-23 21:15","tradable_from_bar":bot.next,"strength":.9}
        bot.on_headline(first)
        bot.on_headline(first)
        self.assertEqual(bot.on_bar(clock,0),0)
        self.assertAlmostEqual(bot.weighted_demand,-1.4)
        bot.daily[0] = 0
        self.assertEqual(bot.on_bar(clock,0),0)
        bot.daily[0] = 10
        bot.on_headline(dict(first,timestamp="2026-12-23 22:16"))
        self.assertEqual(bot.on_bar(clock,0),-1)

    def test_confirmed_energy(self):
        bot = Strategy(2000.)
        bot.next = "2026-12-24 08:00"
        clock = {"next_bar":bot.next}
        first = {"category":"ENERGY_COSTS","window":"pre_open","sentiment":"negative",
                 "timestamp":"2026-12-24 05:15","tradable_from_bar":bot.next,"strength":.9}
        bot.on_headline(first)
        self.assertEqual(bot.on_bar(clock,0),0)
        bot.on_headline(dict(first,timestamp="2026-12-24 06:55"))
        self.assertEqual(bot.on_bar(clock,0),1)
        bot.prepare("2026-12-25 08:00")
        self.assertEqual(bot.energy,0)

    def test_future_and_duplicate_headlines(self):
        bot = seed(self.rows, self.news)
        d = bot.next[:10]
        item = {"category":"ENERGY_COSTS","window":"intraday","sentiment":"negative",
                "timestamp":d+" 09:15","tradable_from_bar":d+" 10:00"}
        for n in [{},item,item,dict(item,timestamp=d+"T09:15:00")]:
            bot.on_headline(n)
        bot.prepare(d+" 09:00")
        self.assertEqual(bot.energy,0)
        bot.prepare(d+" 10:00")
        self.assertEqual(bot.energy,1)
        self.assertEqual(bot.hours,10)


if __name__ == "__main__":
    unittest.main()
