"""Read-only cross-check of the challenge 11 session. Never places orders."""
import datetime
import getpass
import time
import statistics
import re
from collections import defaultdict
import my_bot as bot

def summary(ticks,orders,account):
    steps=sorted(ticks)
    if steps!=list(range(len(steps))) or not steps:
        print('Incomplete tick history',len(steps))
        return
    by_step=defaultdict(list)
    for item in orders.values():
        by_step[item['step']].append(item)
    signals=set()
    cash=1_000_000.
    pos=0
    initial=cash
    hourly=[]
    wins=losses=0
    trades=[]
    mismatches=[]
    late=[]
    fills=[]
    anchor=None
    for i in steps:
        px,trigger=ticks[i]
        if trigger:
            signals.add((i+1)//12)
        for f in by_step[i]:
            q=int(f['qty'])*(1 if f['side']=='buy' else -1)
            if pos==0:
                anchor=cash
            pos+=q
            cash-=q*bot.LOT_T*float(f['price'])
            fills.append((i,q,pos,float(f['price'])))
            if pos!=f['position']:
                mismatches.append(('fill',i,pos,f['position']))
            if not pos and anchor is not None:
                trades.append(cash-anchor)
                anchor=None
            if i%12!=11 and i!=0:
                late.append(i)
        eq=cash+pos*bot.LOT_T*px
        hourly.append(eq/initial-1)
        initial=eq
        if (i+1)%12==0 and i<2039 and i+2<len(steps):
            if (pos<0)!=((i+1)//12 in signals):
                mismatches.append(('trigger',i,pos))
    log=bot.HERE/'live.log'
    expected=[]
    for line in log.read_text().splitlines():
        m=re.search(r'(buy|sell) (\d+) -> (-?\d+) lots',line)
        if m:
            expected.append((int(m[2])*(1 if m[1]=='buy' else -1),int(m[3])))
    print(datetime.datetime.now().strftime('%H:%M:%S'),'steps',len(steps),'signals',len(signals),
          'orders',len(fills),'closed',len(trades),'wins',sum(t>0 for t in trades),'position',pos,
          'off-boundary',late,'mismatches',mismatches[:4],
          'matches logged orders',expected==[(q,p) for _,q,p,_ in fills])
    print('marked equity from fills',round(eq,2),'account',account['equity'],'trade count',account['completed_trades'])
    if len(steps)==2040 or not pos:
        sd=statistics.stdev(hourly)
        print('Estimated hourly Sharpe',round(statistics.mean(hourly)/sd,6) if sd else None)
    if len(steps)==2040:
        print('Net closed P&L',round(sum(trades),2),'end position',pos)
        print('Exit sign counts',sum(t>0 for t in trades),sum(t<0 for t in trades),sum(t==0 for t in trades))
        print('Final trades logged, count',len(expected))
        print('First and last execution',fills[:1],fills[-1:])

def verify(c):
    ticks={}
    orders={}
    seq=-1
    deadline=time.monotonic()+1400
    while time.monotonic()<deadline:
        try:
            resp=c.ticks(since=seq)
            if resp.get('reset'):
                print('Tick gap cannot be recovered')
                return
            for t in resp['ticks']:
                ticks[t['step']]=(t['mid'],any(bot.on_headline(x) for x in t.get('news') or []))
                seq=t['seq']
            a=c.account()
            for f in a['history']:
                orders[f['order_id']]=f
            summary(ticks,orders,a)
            if len(ticks)>=2040:
                return
            if 'Session over' in (bot.HERE/'live.log').read_text() and not resp['ticks']:
                print('Server stopped returning ticks at',len(ticks))
                return
            time.sleep(min(55,max(3,(2040-len(ticks))*.5+1)))
        except bot.APIError as exc:
            print('Read failed',exc.status)
            if exc.status in (401,403,404,409):
                return
            time.sleep(15)
if __name__=='__main__':
    with bot.Client(bot.SERVER,getpass.getpass('Bot key: ').strip(),timeout=6,retries=1) as c:
        verify(c)
