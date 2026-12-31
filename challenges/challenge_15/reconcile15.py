"""Read-only reconciliation for challenge 15. Retain mids and fills only in memory."""
from my_bot import SERVER,Client,TOTAL,seed,verify,getpass,time,ROOT
from statistics import mean,pstdev
from math import sqrt
from collections import defaultdict,Counter
import re

def local():
    s=(ROOT/"session15.log").read_text().split("First live tick")[-1]
    return [(int(step),int(q)) for step,q in re.findall(r'\b(\d+) \d{4}-\d+-\d+ \d+:\d+ order=([+-]\d+) target=[+-]\d+ filled \d+',s)]

def result(prices,orders):
    pos=0
    prev=seed()[-1]
    eq=peak=1e6
    draw=0.
    returns=[]
    wins=completed=same_bar=0
    entry=None
    trade=0.
    bystep=defaultdict(list)
    for step,q,price in orders:
        bystep[step].append((q,price))
    for j,p in enumerate(prices):
        gain=25*pos*(p-prev)
        trade+=gain
        cost=0.
        adjustments=bystep[j].copy()
        if j==TOTAL-1 and pos+sum(q for q,_ in adjustments):
            q=-(pos+sum(q for q,_ in adjustments))
            adjustments.append((q,p*(1+(.00025 if q>0 else -.00025))))
        for q,fill in adjustments:
            amount=q*25*(fill-p)
            cost+=amount
            if pos and pos*(pos+q)<=0:
                closing=amount*abs(pos/q)
                if entry is not None and j>entry:
                    wins+=trade>closing
                    completed+=1
                else:
                    same_bar+=1
                trade=closing
            if pos*(pos+q)<=0:
                entry=j if pos+q else None
            trade-=amount
            pos+=q
        returns.append((gain-cost)/eq)
        eq+=gain-cost
        peak=max(peak,eq)
        draw=max(draw,1-eq/peak)
        prev=p
    sr=mean(returns)/pstdev(returns) if pstdev(returns) else 0.
    print('Reconstruction bars',len(prices),'equity',round(eq,3),'position',pos,'completed',completed,'wins',wins,'excluded same-bar round trips',same_bar,
          'hourly Sharpe',round(sr,6),'SR170',round(sr*sqrt(TOTAL),5),'maximum drawdown pct',round(100*draw,4),flush=True)
    return eq

def inspect(c,prices,fills):
    m=c.market()
    verify(m)
    a=c.account()
    hist=a.get('history') or []
    print('Account',m.get('state'),m.get('step'),'equity',a.get('equity'),'position',a.get('position'),
          'completed',a.get('completed_trades'),'history rows',len(hist),flush=True)
    for row in reversed(hist):
        fills[row['order_id']]=(min(TOTAL-1,row['step']),int(row['qty'])*(1 if row['side']=='buy' else -1),row['price'])
    pairs=list(fills.values())
    intended=local()
    print('Order log length',len(intended),'unique fills',len(pairs),
          'actual vs target steps',Counter(i-j for (i,x,_),(j,y) in zip(pairs,intended)),
          'quantity mismatches',sum(x!=y for (i,x,_),(j,y) in zip(pairs,intended)),flush=True)
    if not prices:
        return
    assert set(prices)==set(range(max(prices)+1))
    seq=[prices[k] for k in range(len(prices))]
    value=result(seq,pairs)
    if len(seq)==TOTAL:
        print('Final account minus reconstruction USD',round(a['equity']-value,4))
        print('Server session metrics',{k:v for k,v in (m.get('qualifier') or {}).items()
                    if ('sharpe' in k or 'score' in k or 'return' in k) and 'underlying' not in k})

def main(c):
    prices={}
    fills={}
    last=-1
    while True:
        t=c.ticks(since=last)
        for item in t.get('ticks') or []:
            k=item.get('step')
            if isinstance(k,int) and 0<=k<TOTAL:
                prices[k]=float(item['mid'])
        last=t.get('seq',last)
        if len(prices)==TOTAL:
            time.sleep(2)
            inspect(c,prices,fills)
            return
        m=c.market()
        if m.get('finished') or m.get('state')=='finished':
            if len(prices)==TOTAL-1 and m.get('step')==TOTAL-1:
                prices[TOTAL-1]=float(m['mid'])
            inspect(c,prices,fills)
            return
        if len(prices)<TOTAL-40:
            inspect(c,prices,fills)
        delay=max(1,min(150,(TOTAL-len(prices)-10)*m.get('seconds_per_step',.5)))
        time.sleep(delay)

if __name__=='__main__':
    with Client(SERVER,getpass.getpass("Bot key: ")) as c:
        main(c)
