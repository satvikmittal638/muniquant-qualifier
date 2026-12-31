"""Exercise the live loop on mocked server refusals. Never connect or alter the bot."""
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
import my_bot
from muniquant_client import Rejected
from test_bot import SIGNAL

def exercise(module, capacity, lost=False, pause=False, fail_cover=False, days=1):
    pos=0
    orders=[]
    def account():
        return {'position':pos,'equity':1e6,'bot':{'position':pos,'active':True}}
    def order(side,qty):
        nonlocal pos
        orders.append((side,qty))
        new=pos+qty*(1 if side=='buy' else -1)
        if pause and len(orders)==1:
            raise Rejected(422,'round paused')
        if fail_cover and side=='buy' and orders.count(('buy',qty))==1:
            raise Rejected(422,'temporary restriction')
        if new < -capacity:
            raise Rejected(422,'test capital limit')
        pos=new
        if lost and len(orders)==1:
            raise my_bot.APIError(0,'lost response')
    def feed():
        nonlocal capacity
        yield dict(type='snapshot',total_steps=2040,state='ready',qualifier={'session':1},news=[SIGNAL])
        for k in range(12*days+1):
            def label(i):
                return f'2026-12-{28+i//12} {8+i%12:02d}:00'
            nxt=label(k+1)
            extra=[dict(SIGNAL,tradable_from_bar=nxt)] if k==11 and days>1 else []
            if k==11 and days>1:
                capacity=5
            yield dict(type='tick',state='running',step=k,mid=1600.,news=extra,
                       qualifier={'bar':label(k),'next_bar':nxt})
        yield dict(type='finished')
    with patch.object(module,'Client') as client,patch.object(module,'check_history'), \
            patch.object(module,'seeded_strategy',return_value=module.Strategy()), redirect_stdout(StringIO()):
        c=client.return_value.__enter__.return_value
        c.stream,c.account,c.order=feed,account,order
        module.run('mock','unused')
    assert pos==0
    return orders

if __name__=='__main__':
    for k in range(6):
        orders=exercise(my_bot,k)
        assert orders==[('sell',q) for q in range(5,max(1,k)-1,-1)]+([('buy',k)] if k else [])
        print('Simulated capacity',k,orders)
    assert exercise(my_bot,5,lost=True)==[('sell',5),('buy',5)]
    assert exercise(my_bot,5,pause=True)==[('sell',5),('sell',5),('buy',5)]
    assert exercise(my_bot,5,fail_cover=True)==[('sell',5),('buy',5),('buy',5)]
    assert exercise(my_bot,3,days=2)==[('sell',5),('sell',4),('sell',3),('sell',2),('buy',5)]
    print('Lost reply, pause, refused cover and next-day limit reset passed.')
