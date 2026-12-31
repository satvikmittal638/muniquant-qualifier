"""Read-only reconciliation for this session. Never persists the live tape, fills or key."""
import getpass
import math
import re
import statistics as st
import time
from my_bot import ROUND,SERVER,START_AT,STEPS,ROOT
from muniquant_client import Client, APIError


def numbers(values):
    return [round(x,6) for x in values]


def report(tape,history,account):
    # Only compare observations returned in both calls. Skip partial history.
    end=max(tape)+1
    if min(tape)!=0 or len(tape)!=end:
        print('Incomplete tick history',len(tape),end)
        return
    orders=sorted([z for z in history.values() if z['step']<end],key=lambda z:z['step'])
    by_step={}
    for z in orders:
        by_step.setdefault(z['step'],[]).append(z)
    if not orders or orders[0]['step']!=0:
        print('Missing first fill')
        return
    cash=1e6
    position=0
    nav=[cash]
    lag=[cash]
    finished=[]
    started=None
    peak=1e6
    dd=0
    entry_count=0
    for k in range(end):
        price=tape[k]
        lag.append(cash+position*price*25)
        for f in by_step.get(k,[]):
            qty=f['qty'] if f['side']=='buy' else -f['qty']
            trade_price=float(f['price'])
            updated=position+qty
            if position and position*updated<=0:
                closed=cash+position*trade_price*25
                if started is not None:
                    finished.append(closed-started)
                    started=None
            if updated and position*updated<=0:
                started=cash+position*trade_price*25
                entry_count+=1
            cash-=trade_price*qty*25
            position=updated
        nav.append(cash+position*price*25)
        peak=max(peak,nav[-1])
        dd=max(dd,1-nav[-1]/peak)
    lag[-1]=nav[-1]
    print('ticks, fills, entries, trades, wins, position',end,len(orders),entry_count,len(finished),
          sum(p>0 for p in finished),position)
    print('replayed equity, net %, drawdown %',numbers([nav[-1],100*(nav[-1]/1e6-1),dd*100]))
    if account:
        print('server equity, pnl, position, bot position, trades, completed',account['equity'],account['pnl'],
              account['position'],(account.get('bot') or {}).get('position'),account['trades'],account['completed_trades'])
    for kind,curve in [('at tick',nav),('following bar',lag)]:
        ret=[b/a-1 for a,b in zip(curve,curve[1:])]
        sr=st.mean(ret)/st.pstdev(ret)
        print(kind,'hourly Sharpe, scaled by sqrt(2040)',numbers([sr,sr*math.sqrt(STEPS)]))
    # Match the local log to the account execution sequence without writing any live order data.
    log=(ROOT/'session.log').read_text()
    matches=re.findall(r'Step (\d+) order ([-+]\d+), target',log)
    logged=[(int(step),int(q)) for step,q in matches if int(step)<end]
    actual=[(f['step'],f['qty'] if f['side']=='buy' else -f['qty']) for f in orders]
    print('local orders, same quantities, same steps',len(logged),[q for _,q in logged]==[q for _,q in actual],
          logged==actual)
    if len(logged)==len(actual):
        print('executions on a different step',sum(i!=j for (i,_),(j,_) in zip(logged,actual)))


def main():
    tape={}
    history={}
    since=-1
    latest=None
    with Client(SERVER,getpass.getpass('Bot key: '),timeout=10,retries=1) as c:
        while True:
            try:
                ticks=c.ticks(since,ROUND)
                if ticks.get('round')!=ROUND or ticks['reset']:
                    print('Round changed or reset, no further requests.')
                    break
                for z in ticks['ticks']:
                    tape[z['step']]=float(z['mid'])
                since=ticks['seq']
                if len(tape)==STEPS:
                    time.sleep(1.5)
                a=c.account()
                if a.get('trades',0)<len(history):
                    break
                latest=a
                for z in a['history']:
                    history[z['order_id']]={k:z[k] for k in ('step','qty','price','side')}
                report(tape,history,a)
                if len(tape)==STEPS:
                    return
            except APIError as e:
                print('Read failed',type(e).__name__)
                if e.status in (401,403,404):
                    break
            remaining=START_AT+STEPS*.5-time.time()
            if remaining < -15:
                break
            time.sleep(max(3,min(105,remaining+1)))
    if tape:
        report(tape,history,latest)

if __name__=='__main__':
    main()
