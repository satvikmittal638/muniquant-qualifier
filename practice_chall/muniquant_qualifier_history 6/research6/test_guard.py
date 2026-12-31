"""Offline checks for the shared-account handover, streaming and stale-tick logic."""
from verify_v2 import history,Replay,v2,patch,Session
from run_session_v2 import GuardedSession
import run_session_v2 as runner
from unittest.mock import Mock
from threading import Event
import time

def test_guard():
    ready={'type':'snapshot','state':'ready','step':-1,'news':[]}
    state={'start_at':time.time()+600,'state':'ready'}
    with GuardedSession('https://offline.invalid','test') as c:
        c.shared=True
        c.start_time=state['start_at']
        with patch.object(Session,'stream',return_value=iter([ready])),patch.object(c,'market',return_value=state),patch.object(c,'account',return_value={'position':0}),patch.object(runner,'alive',side_effect=[True,True,False]),patch.object(runner,'note') as log:
            try: c.order('buy',1)
            except RuntimeError: pass
            else: raise AssertionError('Should not order while in standby')
            assert not c.armed
            assert list(c.stream())==[ready]
            assert c.armed
            assert 'STANDBY' in log.call_args_list[0].args[0]
    with GuardedSession('https://offline.invalid','test') as c:
        c.shared=True
        c.start_time=state['start_at']
        with patch.object(Session,'stream',return_value=iter([ready])),patch.object(c,'market',return_value=state),patch.object(c,'account',return_value={'position':1}):
            try: list(c.stream())
            except runner.PositionChanged: pass
            else: raise AssertionError('Missed changed shared account')
            assert not c.armed
    print('Handover guards passed')

def test_feed():
    ds,bars,news=history()
    bs=bars[-120:]
    seed=[b['close'] for b in bars[-181:-120]]
    msgs=list(Replay(bs,news).stream())
    ref=v2.Strategy(seed)
    expected=[]
    for m in msgs:
        x=ref.update(m)
        if x is not None and x!=(expected[-1] if expected else 0):
            expected.append(x)
    assert len(expected)>1
    class MockFeed:
        pos=0
        def __init__(self):
            self.done=Event()
            self.orders=[]
        def stream(self):
            for m in msgs:
                yield m
                if m['type']=='tick':
                    assert self.done.wait(1)
                    self.done.clear()
        def order(self,side,qty):
            self.pos+=qty if side=='buy' else -qty
            self.orders.append(self.pos)
        def position(self):
            return self.pos
    feed=MockFeed()
    class Observe(v2.Strategy):
        def update(self,m):
            # Signal the previous tick was consumed before accepting the next.
            out=super().update(m)
            if m['type']=='tick':
                from threading import Timer
                Timer(.004,feed.done.set).start()
            return out
    with patch.object(v2,'Strategy',Observe):
        v2.trade(feed,seed,lambda _:None,clock=lambda:len(feed.orders)*.51,buffered=True)
    assert feed.orders==expected
    # Stall position lookup to let stale ticks build up. No order on a stale signal.
    class Stale(MockFeed):
        def stream(self):
            for m in msgs:
                yield m
            self.done.set()
        def position(self):
            assert self.done.wait(1)
            return self.pos
    stale=Stale()
    v2.trade(stale,seed,lambda _:None)
    assert not stale.orders
    print('Threaded stream matched the reference, stale orders suppressed')
if __name__=='__main__':
    test_guard()
    test_feed()
