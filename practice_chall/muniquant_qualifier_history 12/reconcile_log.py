"""Reconstruct flat-to-flat PnL and attribution using actual fill prices only."""
from pathlib import Path
from collections import defaultdict
import re
from statistics import median
from decimal import Decimal

def read_fills():
    log=Path(__file__).with_name('session.log').read_text()
    return re.findall(r'step=(\d+) (buy|sell) (\d+) fill=(\S+) fill_step=(\S+) mid=(\S+) position=([+-]?\d+) target=([+-]?\d+) (\d+)ms',log)

def ledger():
    fills=read_fills()
    trades=[]
    pos=0
    cash=Decimal(0)
    fees=Decimal(0)
    last={}
    entry_day=0
    for stamp,side,qty,price,_,mid,position,want,ms in fills:
        step=int(stamp)
        delta=int(qty)*(1 if side=='buy' else -1)
        fill=Decimal(price)
        fees+=25*delta*(fill-Decimal(mid))
        assert pos+delta==int(position) and abs(delta)<=5 and abs(pos+delta)<=5
        if pos and pos*(pos+delta)<=0:
            trades.append((entry_day,cash+pos*fill*25-entry))
        if (pos+delta) and pos*(pos+delta)<=0:
            entry=cash+pos*fill*25
            entry_day=((step+1)//12)%5
        cash-=25*delta*fill
        pos+=delta
        last[step]=(pos,int(want))
        if step==1775:
            assert cash==Decimal('28852.75') and not pos and len(trades)==76
    assert pos==0 and sum(v for _,v in trades)==cash
    print('Orders',len(fills),'two-order ticks',len(fills)-len(last),'median ms',median(int(f[-1]) for f in fills))
    print('Unfinished adjustments',[(k,v) for k,v in last.items() if v[0]!=v[1]])
    print('Final position',pos,'net USD',cash,'equity USD',cash+1000000,'cost versus displayed mids',fees)
    print('Closed trades',len(trades),'profitable',sum(v>0 for _,v in trades),'net wins %',100*sum(v>0 for _,v in trades)/len(trades))
    print('Trade PnL by entry weekday',[(day,float(sum(v for i,v in trades if i==j))) for j,day in enumerate(['Mon','Tue','Wed','Thu','Fri'])])
    print('Last step traded',max(last))
    return trades

if __name__=='__main__':
    ledger()
