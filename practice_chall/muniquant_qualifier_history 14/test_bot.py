"""No network. Replay the last two sessions with the live event handler."""
import unittest
from unittest.mock import patch
import backtest
import my_bot as bot
from strategy import Strategy


class Replay:
    def __init__(self, rows):
        self.rows = rows
        self.held = 0
        self.positions = []
        self.orders = 0

    def account(self):
        return dict(position=self.held, equity=1e6, bot=dict(position=self.held, active=True))

    def order(self, side, qty):
        assert side in ('buy','sell') and 0 < qty <= 5
        self.held += qty if side == 'buy' else -qty
        assert -5 <= self.held <= 5
        self.orders += 1
        return {'filled': qty}

    def stream(self, **kwargs):
        yield dict(type='snapshot', step=-1, state='running', round=bot.ROUND, news=self.rows[0][4])
        for k, row in enumerate(self.rows):
            self.positions.append(self.held)
            following = self.rows[k+1] if k+1 < len(self.rows) else None
            tick = dict(type='tick', step=k, mid=row[3], news=following[4] if following else [],
                        qualifier={'next_bar': following[0] if following else None}, round=bot.ROUND)
            yield tick
            yield tick  # duplicate
        yield dict(type='finished', round=bot.ROUND)


class BotTests(unittest.TestCase):
    def test_replay(self):
        data = backtest.dataset()
        for offset in (len(data)-4080, len(data)-2040):
            rows = data[offset:offset+2040]
            replay = Replay(rows)
            signals = bot.Signals()
            signals.var, signals.close, signals.pending = rows[0][5], rows[0][2], []
            with patch.object(bot,'CLOCK',[row[:2] for row in rows]):
                bot.trade(replay, signals)
            ref, held = Strategy(), 0
            for k, (bar, wd, price, close, news, var) in enumerate(rows):
                target = ref.target(bar,wd,news,var,price,held)
                held = target if k else 0
                self.assertEqual(held, replay.positions[k], (bar, k))
            self.assertEqual(replay.orders, backtest.simulate(rows, Strategy())[-1])
            backtest.simulate(rows, Strategy(inventory_bp=-12), delayed=True)

    def test_recovery_and_missing_fields(self):
        s=bot.Signals()
        s.snapshot(dict(step=-1))
        self.assertLess(s.rule.base, 0)
        self.assertIsNone(s.tick({},0))
        self.assertIsNone(s.tick(dict(step=0, mid=3020.,recovered=True),0))
        self.assertIsNone(s.tick(dict(step=0, mid=3021.),0))
        self.assertEqual(s.close, 3020.)
        self.assertIsNone(s.tick(dict(step=1, mid=3021.),0))
        self.assertLess(s.tick(dict(step=2, mid=3020.,news=[],qualifier=dict(next_bar=bot.CLOCK[3][0])),0), 0)

    def test_first_tuesday(self):
        original = bot.Signals()
        self.assertEqual(len(original.pending), 4)
        self.assertTrue(any(n.get('category')=='GEOPOLITICS' and n.get('sentiment')=='positive'
                            and n.get('timestamp')=='2026-12-28 20:43' for n in original.pending))
        for source in ['csv','snapshot','both']:
            s=bot.Signals()
            batch=[dict(n,step=-1) for n in s.pending] if source!='csv' else []
            if source=='snapshot':
                s.pending=[]
            s.snapshot(dict(step=-1,news=batch))
            self.assertLess(s.rule.base,0)
            self.assertLess(s.tick(dict(step=0,mid=s.close,news=[],
                                        qualifier={'next_bar':bot.CLOCK[1][0]}),0),0)

    def test_stale_tick_then_live_exit(self):
        c=Replay([])
        c.stream=lambda **kwargs:iter([
            dict(type='snapshot',round=bot.ROUND,state='running',step=-1,news=[]),
            dict(type='tick',step=0,mid=3018.5,ts=1,news=[],qualifier={'next_bar':bot.CLOCK[1][0]}),
            dict(type='tick',step=1,mid=3018.5,news=[],qualifier={'next_bar':bot.CLOCK[2][0]}),
            dict(type='tick',step=11,mid=3018.5,news=[],qualifier={'next_bar':bot.CLOCK[12][0]}),
            dict(type='finished',round=bot.ROUND)])
        with self.assertLogs('qualifier',level='WARNING'):
            bot.trade(c,bot.Signals())
        self.assertEqual(c.orders,2)
        self.assertEqual(c.held,0)

    def test_no_trade_on_bad_round(self):
        c=Replay([])
        c.stream=lambda **kwargs: iter([dict(type='snapshot',round='wrong')])
        with self.assertRaises(SystemExit):
            bot.trade(c, bot.Signals())
        self.assertEqual(c.orders,0)

    def test_geo_and_macro(self):
        s=Strategy()
        self.assertGreater(s.target('2026-12-29 08:00','Tue',[],1,3000,0),0)
        self.assertEqual(Strategy().target('2026-12-29 08:00','Tue',[],1,3000,0,complete=False),0)
        n=dict(category='MACRO',window='intraday',sentiment='positive',tradable_from_bar='2026-12-30 10:00')
        self.assertEqual(s.target('2026-12-30 09:00','Wed',[n],1,3000,0),0)
        held=s.target('2026-12-30 10:00','Wed',[n],1,3000,0)
        self.assertGreater(held,0)
        self.assertEqual(s.target('2026-12-30 11:00','Wed',[n],1,3000,held),0)


if __name__=='__main__':
    unittest.main()
