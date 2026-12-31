"""Offline checks for the one-shot challenge 10 execution path."""
import contextlib
import io
import unittest
import numpy as np
import pandas as pd
from backtest import C, O, LIVE, BARS, LOT, FEE, replay, simulate
from my_bot import Strategy, bar_at, trade, verify_market, bounded
from muniquant_client import ServerUnavailable, Rejected, RateLimited


def tick(i, mid, sentiment=None, recovered=False):
    msg=dict(type='tick',step=i,mid=mid,recovered=recovered)
    if not recovered:
        msg['qualifier']=dict(bar=bar_at(i),next_bar=bar_at(i+1))
    if sentiment:
        msg['news']=[dict(tradable_from_bar=bar_at(i+1),category='ENERGY_COSTS',
                          sentiment=sentiment,window='intraday')]
    return msg


class Feed:
    def __init__(self,msgs,timeout=False):
        self.msgs=msgs
        self.orders=[]
        self.pos=0
        self.timeout=timeout

    def stream(self, **kwargs):
        yield dict(type='snapshot',state='ready',step=-1)
        yield from self.msgs
        yield dict(type='finished')

    def order(self,side,qty):
        self.orders.append((side,qty))
        self.pos+=qty if side=='buy' else -qty
        if self.timeout:
            self.timeout=False
            raise ServerUnavailable(0,'timeout')
        return {'filled':qty}

    def account(self):
        return dict(position=10,equity=1e6,bot=dict(position=self.pos,active=True))


class Checks(unittest.TestCase):
    def test_replay(self):
        np.testing.assert_array_equal(LIVE,replay())

    def test_dates(self):
        dates=pd.bdate_range('2026-12-25',periods=170)
        for i in range(BARS):
            self.assertEqual(bar_at(i),f'{dates[i//12]:%Y-%m-%d} {8+i%12:02}:00')
        with self.assertRaises(RuntimeError):
            verify_market(dict(total_steps=BARS,steps_per_day=12,step=0,
                               qualifier=dict(next_bar='2026-12-25 08:00')))

    def test_duplicate_recovery_and_conflict(self):
        b=Strategy(100.)
        self.assertEqual(b.on_bar(tick(0,101)),0)
        self.assertIsNone(b.on_bar(tick(0,101)))
        self.assertIsNone(b.on_bar(tick(1,102,'positive',True)))
        self.assertEqual(b.on_bar(tick(2,103,'positive')),0)
        self.assertEqual(b.on_bar(tick(3,102)),-1)
        self.assertEqual(b.on_bar(tick(4,102)),0)
        self.assertEqual(b.on_bar(tick(6,103)),0)
        self.assertIsNone(b.on_bar({}))

    def test_incomplete_news_and_expiry(self):
        b=Strategy(100.)
        msg=tick(0,100,'positive')
        msg['news'][0]['tradable_from_bar']=bar_at(2)
        msg['news'].append({})
        self.assertEqual(b.on_bar(msg),0)
        for i in range(1,12):
            self.assertEqual(b.on_bar(tick(i,100+i)),-3 if 4<=i<=5 else (-2 if 3<=i<=10 else 0))
        self.assertEqual(b.on_bar(tick(12,112)),0)

    def test_noon(self):
        b=Strategy(100.)
        mids=[101,100,99,98,99,98,97]
        self.assertEqual([b.on_bar(tick(i,x,'positive' if i==3 else None))
                          for i,x in enumerate(mids)],[0,0,0,2,1,1,0])

    def test_limits(self):
        self.assertEqual(bounded(3,2461.5,1e6,20),3)
        self.assertEqual(bounded(3,19000,1e6,20),2)
        self.assertEqual(bounded(-2,10000,1e6,1),-1)
        self.assertEqual(bounded(3,2461.5,0,20),0)

    def test_open_and_negative(self):
        b=Strategy(100.)
        self.assertEqual(b.on_bar(tick(0,100,'negative')),0)
        self.assertEqual(b.on_bar(tick(11,100,'positive')),3)
        self.assertEqual(b.on_bar(tick(12,100,'positive')),1)
        self.assertEqual(b.on_bar(tick(13,100,'negative')),0)

    def test_fourth_rise(self):
        for last,extra in [(100.55,0),(100.60,1),(100.65,1)]:
            b=Strategy(99.)
            for i,x in enumerate([100.,100.1,100.2,last]):
                p=b.on_bar(tick(i,x))
            self.assertEqual(p,-2-extra)
            self.assertEqual(b.on_bar(tick(4,100.2)),-2-extra)
            self.assertEqual(b.on_bar(tick(5,100.1)),-1)

    def test_order_sizes(self):
        # Enumerate every possible up/down/unchanged sequence through noon.
        import itertools
        for changes in itertools.product((-1,0,1),repeat=7):
            b=Strategy(100.)
            low=high=0
            for i,x in enumerate(np.cumsum(changes)+100):
                base=b.on_bar(tick(i,float(x)))
                self.assertLessEqual(max(high-base,base+1-low),5)
                low,high=base,base+1

    def test_fill_timeout(self):
        f=Feed([tick(0,100,'positive'),tick(1,99),tick(2,98)],timeout=True)
        with contextlib.redirect_stdout(io.StringIO()):
            trade(f,Strategy(101))
        self.assertEqual(f.orders,[('buy',1),('sell',1)])
        self.assertEqual(f.pos,0)

    def test_first_open_seed(self):
        self.assertEqual(C[-1],2461.5)
        for first,want in [(2462.,-1),(2461.5,0),(2461.,0)]:
            b=Strategy(float(C[-1]))
            for i,price in enumerate([first,2463.,2464.]):
                p=b.on_bar(tick(i,price))
            self.assertEqual(p,want)

    def test_all_historical_five_lot_changes(self):
        jumps=np.flatnonzero(abs(np.diff(LIVE))==5)+1
        self.assertEqual(len(jumps),6)
        for j in jumps:
            self.assertEqual((j%12,LIVE[j-1],LIVE[j]),(0,-2,3))
            # Start one day before a reversal. The opening signal at
            # the first bar of this replay expires before any streak.
            from backtest import EP
            f=Feed([tick(i,C[j-12+i],'positive' if EP[j-11+i] else None) for i in range(12)])
            with contextlib.redirect_stdout(io.StringIO()):
                trade(f,Strategy(O[j-12]))
            self.assertEqual(f.orders[-1],('buy',5))
            self.assertEqual(f.pos,3)

    def test_reversal_failure(self):
        for mode,expected,position in [
                ('refused',[5,2],0), ('refused_twice',[5,2,2],0),
                ('limited',[5,2],0), ('timeout',[5,3],0), ('partial',[5,1],0)]:
            class RefusingFeed(Feed):
                def order(self,side,qty):
                    if qty==5 or (mode=='refused_twice' and len(self.orders)==1):
                        self.orders.append((side,qty))
                        if mode=='limited':
                            raise RateLimited(429,'limit')
                        if mode=='timeout':
                            self.pos=3
                            raise ServerUnavailable(0,'lost reply')
                        if mode=='partial':
                            self.pos=-1
                            return {'filled':1}
                        raise Rejected(422,'order refused')
                    return super().order(side,qty)
            f=RefusingFeed([tick(11,100,'positive'),tick(12,99)])
            f.pos=-2
            with contextlib.redirect_stdout(io.StringIO()):
                trade(f,Strategy(101))
            self.assertEqual([q for side,q in f.orders],expected)
            self.assertEqual(f.pos,position)
            self.assertEqual(f.orders[-1][0],'sell' if mode=='timeout' else 'buy')

    def test_confirmed_rejection_flattens_same_tick(self):
        class Refusal(Feed):
            def order(self,side,qty):
                if qty==5:
                    self.orders.append((side,qty))
                    raise Rejected(422,'position limit')
                return super().order(side,qty)
        f=Refusal([tick(11,100,'positive')])
        f.pos=-2
        with contextlib.redirect_stdout(io.StringIO()):
            trade(f,Strategy(101))
        self.assertEqual(f.orders,[('buy',5),('buy',2)])
        self.assertEqual(f.pos,0)

    def test_one_order_per_change(self):
        f=Feed([tick(i,101+i,'positive' if i==3 else None) for i in range(12)])
        with contextlib.redirect_stdout(io.StringIO()):
            trade(f,Strategy(100))
        # Positive news offsets one short at step 3 and expires at step 4.
        self.assertEqual(f.orders,[('sell',1),('sell',1),('sell',1),('buy',1),('buy',2)])

    def test_independent_cash_ledger(self):
        p=0
        cash=1_000_000.
        eq=[]
        for i,q in enumerate(LIVE):
            delta=q-p
            cash-=LOT*delta*O[i]*(1+np.sign(delta)*FEE)
            p=q
            eq.append(cash+LOT*p*C[i])
        eq[-1]-=LOT*abs(p)*C[-1]*FEE
        v=simulate(LIVE)
        np.testing.assert_allclose(np.cumprod(1+v.returns)*1e6,eq,atol=1e-6,rtol=0)

    def test_reversal_and_liquidation(self):
        v=simulate(np.array([0,1,-1]),stop=3)
        net=LOT*(C[1]-O[1]-(C[2]-O[2])-FEE*(O[1]+2*O[2]+C[2]))
        self.assertAlmostEqual(v.net*1e6,net)
        self.assertEqual(v.trades,2)
        self.assertEqual(v.hit,.5)


if __name__=='__main__':
    unittest.main()
