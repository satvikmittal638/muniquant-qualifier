"""Offline checks. The exchange stub has no network client."""
import io
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from muniquant_client import Rejected
from my_bot import BARS, TOTAL, Live, Strategy, verify, seed
from backtest15 import history, simulate


class Exchange:
    def __init__(self):
        self.pos = 0
        self.orders = []
        self.reject = False
        self.reads = 0
        self.messages = []

    def account(self):
        self.reads += 1
        return dict(bot=dict(active=True, position=self.pos), position=self.pos, equity=1_000_000)

    def order(self, side, amount):
        if self.reject:
            self.reject = False
            raise Rejected(422, "Refusal test")
        self.orders.append((side, amount))
        self.pos += amount if side == "buy" else -amount
        return dict(filled=amount)

    def market(self):
        return dict(label="muniQuant Qualifier", total_steps=TOTAL, state="ready",
                    qualifier=dict(session=1, rank_by="sharpe", next_bar=BARS[0]))

    def stream(self):
        return iter(self.messages)


def tick(i, news=None):
    nxt = BARS[i+1] if i+1 < TOTAL else None
    return dict(type="tick", step=i, mid=1500.5, news=news or [],
                qualifier=dict(bar=BARS[i], next_bar=nxt))


def event(category, hour, sentiment="positive"):
    return dict(category=category, timestamp=f"2026-12-30 {hour:02}:45", sentiment=sentiment,
                tradable_from_bar=f"2026-12-30 {hour+1:02}:00")


class Tests(unittest.TestCase):
    def setUp(self):
        self.ex = Exchange()
        self.bot = Live(self.ex)
        self.bot.sync()
        self.a = event("INVENTORIES", 8)
        self.b = event("TRADE_POLICY", 10)
        context = redirect_stdout(io.StringIO())
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def test_delayed_news_and_flat(self):
        self.bot.process(tick(0, [self.a, self.b]))
        self.bot.process(tick(1))
        self.assertEqual(self.ex.pos, 0)
        self.bot.process(tick(2))
        self.bot.process(tick(2))
        self.assertEqual(self.ex.orders, [("buy", 4)])
        for i in range(3, 12):
            self.bot.process(tick(i))
        self.assertEqual(self.ex.pos, 0)

    def test_unmatched(self):
        self.bot.process(tick(0, [self.a, self.a]))
        self.bot.process(tick(1, [event("TRADE_POLICY", 9, "negative")]))
        for i in range(2, 6):
            self.bot.process(tick(i))
        self.assertEqual(self.ex.orders, [("sell", 1)])

    def test_resync(self):
        self.bot.process(tick(0, [self.a]))
        self.bot.process(dict(step=1, mid=1500, recovered=True))
        self.bot.process(dict(step=2, mid=1500, recovered=True, news=[self.b]))
        self.bot.process(dict(tick(3), ts=time.time()-5))
        self.assertEqual(self.ex.pos, 0)
        self.bot.process(tick(4))
        self.assertEqual(self.ex.pos, 4)

    def test_refusal(self):
        self.ex.messages = [dict(type="snapshot", state="ready", step=-1)] + [tick(i) for i in range(12)]
        self.ex.reject = True
        self.bot.run()
        self.assertEqual(self.ex.orders, [("sell", 1), ("buy", 1)])

    def test_wrong_session(self):
        m = self.ex.market()
        m["qualifier"]["next_bar"] = BARS[1]
        self.assertRaises(ValueError, verify, m)
        self.assertRaises(ValueError, self.bot.process, dict(tick(0), qualifier=dict(bar="wrong")))

    def test_reversal(self):
        self.bot.pos = self.ex.pos = 5
        k = BARS.index("2027-07-05 08:00")-1
        self.bot.last = k-1
        self.bot.process(tick(k))
        self.assertEqual(self.ex.orders, [("sell", 5), ("sell", 2)])
        self.assertEqual(self.ex.pos, -2)

    def test_duplicate_news_keeps_earliest(self):
        self.bot.process(tick(0, [self.a, event("INVENTORIES", 11), event("TRADE_POLICY", 8)]))
        self.assertEqual(self.ex.pos, 4)

    def test_fill_needs_no_immediate_read(self):
        before = self.ex.reads
        self.bot.process(tick(0, [self.a, event("TRADE_POLICY", 8)]))
        self.assertEqual(self.ex.reads, before)
        self.assertEqual(self.bot.pos, 4)

    def test_unknown_outcome_reconciles_without_missing_next_trade(self):
        self.ex.messages = [tick(i) for i in range(7)]
        self.ex.reject = True
        self.bot.run()
        self.assertEqual(self.ex.orders, [("sell", 1)])

    def test_ambiguous_fill_no_duplicate(self):
        from muniquant_client import ServerUnavailable
        order = self.ex.order
        def timeout_after_fill(side, amount):
            order(side, amount)
            raise ServerUnavailable(503, "ack lost")
        self.ex.order = timeout_after_fill
        self.ex.messages = [tick(i) for i in range(7)]
        self.bot.run()
        self.assertEqual(self.ex.orders, [("sell", 1)])
        self.assertEqual(self.bot.pos, -1)

    def test_slow_first_fill_defers_second(self):
        k = BARS.index("2027-07-05 08:00")-1
        self.bot.last = k-1
        self.bot.pos = self.ex.pos = 5
        with patch("my_bot.time.monotonic", side_effect=[1,1,1,1.4,1.4]):
            self.bot.process(tick(k))
        self.assertEqual(self.ex.orders, [("sell", 5)])

    def test_analyst_strict_rally_and_tradability(self):
        for close,expected in [(101,0),(101.5,-1)]:
            s = Strategy([100]*60+[close], adaptive=False)
            item = event("ANALYST_RESEARCH",9,"negative")
            s.on_headline(item)
            self.assertEqual(s.on_bar(BARS[1]),0)
            s.update(close)
            s.on_headline(item)
            self.assertEqual(s.on_bar(BARS[2]),expected)
            for j in range(3,15):
                s.update(close)
                base = -int(6<=j<12)
                self.assertEqual(s.on_bar(BARS[j]),base + (expected if j<14 else 0))

    def test_analyst_refresh_without_stacking(self):
        s = Strategy([100]*60+[102], adaptive=False)
        for j in range(1,16):
            if j in (1,3):
                s.on_headline(event("ANALYST_RESEARCH",j+7,"negative"))
            self.assertEqual(s.on_bar(BARS[j]),-int(6<=j<12)-int(j<15))
            s.update(102)

    def test_analyst_in_initial_snapshot(self):
        self.bot.strategy = Strategy([100]*60+[102], adaptive=False)
        item = dict(category="ANALYST_RESEARCH",sentiment="negative",tradable_from_bar=BARS[0])
        self.bot.snapshot(dict(step=-1,news=[item]))
        self.assertEqual(self.bot.strategy.short_left,12)
        self.assertEqual(self.ex.orders,[])

    def test_late_cold_start(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "opening.json"
            ref = Live(self.ex, file)
            rows = [dict(tick(j), mid=1500.5 + j%19, seq=j+100) for j in range(2020)]
            for t in rows:
                ref.process(t,historical=True)
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)
            self.ex.ticks = lambda since: dict(ticks=rows[-2000:])
            bot = Live(self.ex, file)
            bot.snapshot(dict(step=2019))
            self.assertEqual(bot.last,2019)
            self.assertEqual(bot.strategy.closes,ref.strategy.closes)
            self.assertEqual(vars(bot.strategy.rsi),vars(ref.strategy.rsi))
            self.assertEqual(self.ex.orders,[])
            self.assertEqual(bot.strategy.on_bar(BARS[2020]),ref.strategy.on_bar(BARS[2020]))

    def test_late_without_cache(self):
        rows = [dict(tick(j),seq=100+j) for j in range(2020)]
        self.ex.ticks = lambda since: (dict(reset=True,ticks=[]) if since==-1
                                      else dict(ticks=[t for t in rows if t["seq"]>since]))
        self.bot.snapshot(dict(step=2019,seq=2119))
        self.assertEqual(self.bot.last,2019)
        self.assertIsNone(self.bot.strategy.rsi)
        self.assertEqual(self.ex.orders,[])
        self.assertEqual(len(self.bot.strategy.closes),61)

    def test_sequence_cursor(self):
        self.bot.process(dict(tick(0),seq=36))
        def recover(since):
            self.assertEqual(since,36)
            return dict(ticks=[dict(tick(1),seq=37)])
        self.ex.ticks = recover
        self.bot.snapshot(dict(step=1,seq=38))
        self.assertEqual(self.bot.last,1)

    def test_429_cooldown(self):
        from muniquant_client import RateLimited
        self.ex.messages = [tick(j) for j in range(10)]
        with patch.object(self.ex,"order",side_effect=RateLimited(429,"slow down",retry_after=2)) as order:
            self.bot.run()
            self.assertEqual(order.call_count,1)
            self.assertGreater(self.bot.cooldown,time.monotonic())

    def test_volatility(self):
        s = Strategy([1500 + 20 * (i%2) for i in range(61)])
        self.assertEqual(s.on_bar("2027-01-01 08:00"), 1)
        self.assertTrue(s.reduced)

    def test_every_target_against_independent_vector_calculation(self):
        from critique15 import weights
        from interactions15 import short, np
        bars, news = history()
        strategy = Strategy([float(bars[0]["open"])])
        targets = []
        for b in bars:
            for item in news[b["timestamp"]]:
                strategy.on_headline(item)
            targets.append(strategy.on_bar(b["timestamp"]))
            strategy.update(float(b["close"]))
        expected = np.clip(weights()+short, -5, 5)
        self.assertEqual(targets, expected.tolist())

    def test_history_replay(self):
        bars, news = history()
        first = len(bars) - TOTAL
        out = simulate(bars, news, first, len(bars))
        self.assertEqual(out["trades"], 145)
        self.assertAlmostEqual(out["net_pct"], 4.4578565625, places=8)
        self.assertEqual(seed()[-1], float(bars[-1]["close"]))
        # Feed all 2,040 historical bars through the actual order path.
        prev = [float(bars[0]["open"])] + [float(b["close"]) for b in bars[:first]]
        times = [b["timestamp"] for b in bars[first:]]
        with patch("my_bot.BARS", times), patch("my_bot.seed", return_value=prev), patch("my_bot.time.monotonic", return_value=100.0) as now:
            live = Live(self.ex)
            live.sync()
            equity = 1_000_000
            for j, b in enumerate(bars[first:]):
                now.return_value = 100 + j * .5
                cl, op = float(b["close"]), float(b["open"])
                before = self.ex.pos
                equity += before * (cl-op) * 25
                nxt = times[j+1] if j+1 < TOTAL else None
                live.process(dict(step=j, mid=cl, news=news.get(nxt, []),
                                  qualifier=dict(bar=times[j], next_bar=nxt)))
                equity -= abs(before - self.ex.pos) * cl * 25 * .00025
            equity -= abs(self.ex.pos) * cl * 25 * .00025
            self.assertAlmostEqual(out["net_pct"], (equity/1_000_000 - 1)*100)
            self.assertEqual(len(self.ex.orders), out["orders"])


if __name__ == "__main__":
    unittest.main()
