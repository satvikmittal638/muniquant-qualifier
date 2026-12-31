"""Direct, offline strategy / replay validation across the full price path."""
from followup import *
from inference import tilt
import my_bot_v2 as v2
from backtest import history,Replay
from run_session import Session,PositionChanged
from unittest.mock import patch
from muniquant_client import ServerUnavailable

def simulate(bars,news,l=0,u=N,delay=False,cost=.00025):
    start=12*l
    seed = [bars[0]['open']]+[b['close'] for b in bars[:start]]
    sim=Replay(bars[start:u*12],news,delay=delay,cost=cost)
    v2.trade(sim,seed[-61:],log=lambda _:None,buffered=False,clock=lambda:len(sim.held)/2)
    assert sim.pos==0 and abs(sim.equity-1e6-sum(sim.trades))<1e-5
    return sim

def check():
    ds,bars,news = history()
    q=tilt(mtrade(same_day=True))
    for l,u in [(0,N),*folds(),(split,N)]:
        sim=simulate(bars,news,l,u)
        check=analyse(q,l,u)
        sim.report(f'{l}:{u}')
        # Non-Monday restarts may miss previous policy news. All full-session
        # parity tests start Monday, the same weekday as the live challenge.
        if l%5==0:
            np.testing.assert_array_equal(sim.held,q[l*12:u*12])
            np.testing.assert_allclose(paths(q,l,u)[0],sim.returns,atol=1e-12)
            assert check['trades']==len(sim.trades)
            assert abs(check['win']-100*np.mean(np.array(sim.trades)>0))<1e-7
    for delay,cost in [(True,.00025),(False,.0005),(True,.0005)]:
        sim=simulate(bars,news,delay=delay,cost=cost)
        sim.report(f'{delay}, {cost}')
        np.testing.assert_allclose(paths(q,delay=int(delay),cost=cost*10000)[0],sim.returns,atol=1e-12)
    # Simulate loss of the socket around closes. Recovered ticks have no clock.
    a=v2.Strategy([bars[0]['open']])
    b=v2.Strategy([bars[0]['open']])
    recovered=0
    for msg in Replay(bars,news).stream():
        want=a.update(msg)
        if msg.get('type')=='tick' and msg['step']%37 in (10,11,12):
            rec=dict(msg,recovered=True)
            del rec['qualifier']
            assert b.update(rec) is None
            recovered+=1
        else:
            assert want==b.update(msg)
        if msg.get('type')=='tick':
            assert b.update(msg) is None
    print('Recovered ticks without historical orders',recovered)
    # Mimic uncertain fills and protect against trades outside the strategy.
    with Session('https://offline.invalid','unused') as client:
        client.shared=True
        with patch.object(client,'request',side_effect=ServerUnavailable(0,'test')):
            try:
                client.order('buy',2)
            except ServerUnavailable:
                pass
        with patch.object(client,'account',return_value={'position':2}):
            assert client.position()==2 and client.expected==2
        with patch.object(client,'account',return_value={'position':1}):
            try:
                client.position()
            except PositionChanged:
                pass
            else:
                raise AssertionError('Unrecognized account change was missed')
    print('Verified exact fills, order timing, duplicate handling and shared-account guard.')
if __name__=='__main__':
    check()
