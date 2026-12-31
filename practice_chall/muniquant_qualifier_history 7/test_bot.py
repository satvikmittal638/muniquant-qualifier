import unittest
from unittest.mock import Mock

from backtest import feed
from my_bot import Trader, Strategy, bar_at, verify


class FakeClient:
    def __init__(self):
        self.position = 0
        self.active = True
        self.sent = []
        self.equity = 1_000_000

    def account(self):
        return {"bot": {"position": self.position, "active": self.active}, "equity": self.equity}

    def order(self, side, qty):
        assert 1 <= qty <= 5
        self.position += qty if side == "buy" else -qty
        self.sent.append((side,qty))
        return {"filled": qty}


def headline(hour, category="ANALYST_RESEARCH", window="intraday", sentiment="positive"):
    return dict(category=category, window=window, sentiment=sentiment,
                tradable_from_bar=bar_at(hour-8))


def tick(hour, *news, **kwargs):
    return dict(type="tick", step=hour-9, mid=2000, news=list(news), state="running",
                qualifier={"next_bar": bar_at(hour-8)}, **kwargs)


class TestBot(unittest.TestCase):
    def setUp(self):
        self.c = FakeClient()
        self.t = Trader(self.c)

    def test_active_history_mismatch(self):
        c = Mock()
        c.http.get.return_value.status_code = 200
        c.http.get.return_value.content = b"other challenge"
        with self.assertRaises(SystemExit):
            verify(c)
        c.order.assert_not_called()

    def test_calendar(self):
        self.assertEqual(bar_at(0), "2026-12-22 08:00")
        self.assertEqual(bar_at(48), "2026-12-28 08:00")
        self.assertEqual(bar_at(2039), "2027-08-16 19:00")

    def test_lots_and_timing(self):
        for early,late,amount in [(False,False,2),(True,False,4),(False,True,4),(True,True,5)]:
            c = FakeClient()
            t = Trader(c)
            if early:
                t.process(dict(type="snapshot", news=[headline(8,"PHYSICAL_DEMAND","pre_open")]))
            hour = 14 if late else 12
            for h in range(9,18):
                msg = tick(h, *([headline(h)] if h == hour else []))
                t.process(msg)
                t.process(msg)
                self.assertEqual(c.position, amount if 14 <= h < 16 else 2 if late and h == 16 else 0)
            sales = [("sell",amount-2),("sell",2)] if late else [("sell",amount)]
            self.assertEqual(c.sent,[("buy",amount)]+sales)

    def test_recovery_and_refusal(self):
        self.t.process(tick(12,headline(12),recovered=True))
        self.t.process(tick(14))
        self.assertEqual(self.c.position,2)
        self.c.position = 0  # buy did not persist across reconnect
        self.t.process(dict(type="hello"))
        self.t.process(tick(15))
        self.t.process(tick(16))
        self.assertEqual(self.c.sent,[("buy",2)])
        self.assertFalse(self.t.process({"type":"finished"}))

    def test_skip_stale_order_and_reconcile_missed_exit(self):
        self.t.process(tick(14,headline(14),recovered=True))
        self.t.process(tick(15))
        self.assertFalse(self.c.sent)
        self.c.position = 4
        self.t.process(dict(type="hello"))
        self.t.process(tick(16,recovered=True))
        self.assertFalse(self.c.sent)
        self.t.process(tick(17))
        self.assertEqual(self.c.sent,[("sell",4)])

    def test_staggered_orders(self):
        for pub,targets in [(10,[0,1,1,0]),(11,[0,2,2,0]),(12,[1,2,1,0])]:
            for multiplier in [1,2]:
                c = FakeClient()
                t = Trader(c)
                if multiplier == 2:
                    t.process(dict(type="snapshot",news=[headline(8,"PHYSICAL_DEMAND","pre_open")]))
                for h in range(9,17):
                    t.process(tick(h,*([headline(h)] if h==pub+1 else [])))
                    if h>=13:
                        self.assertEqual(c.position,targets[h-13]*multiplier)
                self.assertEqual(len(c.sent),4 if pub==12 else 2)

    def test_refused_entry_does_not_short(self):
        self.c.order = Mock(return_value={"filled":0})
        self.t.process(tick(14,headline(14)))
        self.t.process(tick(15))
        self.t.process(tick(16))
        self.t.process(tick(17))
        self.c.order.assert_called_once_with("buy",4)

    def test_no_late_reentry(self):
        self.t.process(tick(14,headline(14),recovered=True))
        self.t.process(tick(16))
        self.assertFalse(self.c.sent)

    def test_partial_reduction_with_small_fill(self):
        self.t.process(tick(14,headline(14)))
        self.c.position = 1
        self.t.process(dict(type="hello"))
        self.t.process(tick(15))
        self.t.process(tick(16))
        self.assertEqual(self.c.position,1)
        self.t.process(tick(17))
        self.assertEqual(self.c.sent,[("buy",4),("sell",1)])

    def test_limits(self):
        self.c.equity = 75_000
        self.t.process(tick(14,headline(14)))
        self.assertEqual(self.c.sent,[("buy",1)])

    def test_skips(self):
        self.t.process({"type":"tick"})
        self.t.process(tick(10,headline(10)))
        self.t.process(tick(14,{},headline(14,sentiment="negative")))
        self.t.process(tick(15,headline(15)))
        self.assertFalse(self.c.sent)
        self.c.active = False
        Trader(self.c).process(tick(14,headline(14)))
        self.assertFalse(self.c.sent)

    def test_wrong_round(self):
        self.t.process(dict(type="snapshot",round=1))
        with self.assertRaises(RuntimeError):
            self.t.process(tick(14,headline(14),round=2))
        self.assertFalse(self.c.sent)

    def test_execution_path_over_all_historical_bars(self):
        from backtest import replay
        data=feed()
        for start in range(0,len(data),2040):
            section=data[start:start+2040]
            c=FakeClient()
            t=Trader(c)
            for j,(bar,items) in enumerate(section):
                before=c.position
                mapped=[dict(n,tradable_from_bar=bar_at(j)) for n in items]
                msg=dict(type="tick",step=j-1,mid=float(bar["open"]),news=mapped,
                         state="running",qualifier={"next_bar":bar_at(j)})
                if j==0:
                    msg["type"]="snapshot"
                t.process(msg)
                change=c.position-before
                self.assertLessEqual(abs(change),5)
                c.equity+=25*(c.position*(float(bar["close"])-float(bar["open"]))
                              -.00025*float(bar["open"])*abs(change))
            self.assertEqual(c.position,0)
            self.assertAlmostEqual(c.equity/1e6-1,replay(section)[0],places=10)

    def test_all_history_vs_independent_publication_filter(self):
        data = feed()
        for j in range(0,len(data),12):
            day = data[j:j+12]
            news = [n for _,items in day for n in items if n["sentiment"] == "positive"]
            pub = [int(n["timestamp"][11:13]) for n in news if n["category"] == "ANALYST_RESEARCH"]
            demand = any(n["category"] == "PHYSICAL_DEMAND" and n["window"] == "pre_open" for n in news)
            lots = min(5,2+2*demand+2*(13 in pub)) if any(10<=h<14 for h in pub) else 0
            for k,(bar,items) in enumerate(day):
                for n in items:
                    self.t.strategy.on_headline(n)
                target = self.t.strategy.on_bar({"next_bar":bar["timestamp"]})
                active = 0 if k == 0 else active
                if target is not None:
                    active = target
                expected = lots // 2 if 10 in pub else lots
                if 12 in pub and k in (5,7):
                    expected = lots // 2
                elif k not in (6,7):
                    expected = 2 if k == 8 and 13 in pub else 0
                self.assertEqual(active,expected)


if __name__ == "__main__":
    unittest.main()
