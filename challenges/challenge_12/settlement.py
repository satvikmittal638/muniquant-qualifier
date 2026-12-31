"""Read-only reconciliation of the team's own Challenge 12 fills and hourly returns."""
from collections import defaultdict
import getpass
from statistics import mean,stdev
import time
from my_bot import SERVER, TOTAL_STEPS, Client, history, APIError
from observe import check,assemble
from shadow import compare


def reconcile(prices, fills):
    events=defaultdict(list)
    for event in fills:
        events[event['step']].append(event)
    cash=1e6
    equity=entry=peak=cash
    drawdown=pos=0
    trades=[]
    path=[]
    hourly=[]
    fee=0
    groups=defaultdict(float)
    for j in range(len(prices)):
        mid=prices[j]
        path.append(pos)
        prior=equity
        for e in events[j]:
            q=e['qty']*(1 if e['side']=='buy' else -1)
            price=e['price']
            fee+=25*q*(price-mid)
            if pos and pos*(pos+q)<=0:
                trades.append(cash+25*pos*price-entry)
            if (pos+q) and pos*(pos+q)<=0:
                entry=cash+25*pos*price
            cash-=25*q*price
            pos+=q
            assert pos==e['position'],(j,pos,e['position'])
        equity=cash+25*mid*pos
        groups[(j//12)%5]+=equity-prior
        peak=max(peak,equity)
        drawdown=max(drawdown,1-equity/peak)
        hourly.append(equity/prior-1)
    if not pos:
        assert abs(sum(trades)-(equity-1e6))<.001
    print('Fill-based path: bars, equity, position, trades, wins, fee vs displayed mid, Sharpe at fill step, DD%',
          len(prices),round(equity,2),pos,len(trades),sum(x>0 for x in trades),round(fee,2),
          round(mean(hourly)/(stdev(hourly) or 1),6),round(drawdown*100,4))
    print('Net dollars by marked weekday, including orders on their fill step',
          [round(groups[k],2) for k in range(5)])
    return path


def watch(c):
    prices={}
    fills={}
    stamp=None
    cursor=-1
    start=list(history())[-1][2]
    while True:
        try:
            m=c.market()
            if stamp is not None and m.get("state")=="ready":
                print("Account reset. Reconcile the log and check the saved site result.")
                return
            check(m)
            if m['state'] not in ('running','finished'):
                raise RuntimeError('Unexpected state')
            block=c.ticks(since=cursor)
            stamp=stamp or block['round']
            assert stamp==block['round']
            ticks=block['ticks']
            for t in ticks:
                prices[t['step']]=t['mid']
            cursor=max([t['seq'] for t in ticks]+[cursor])
            assert prices and max(prices)+1==len(prices)
            a=c.account()
            for event in reversed(a['history']):
                key=(event['step'],event.get('order_id'),event['position'],event['price'])
                fills[key]=event
            print('Server step, state, equity, orders, completed, position, available fills',
                  m['step'],m['state'],a['equity'],a['trades'],a['completed_trades'],a['position'],len(fills))
            path=reconcile(prices,list(fills.values()))
            if m['state']=='finished':
                print('Terminal events',[(f['kind'],f['step'],f['qty']) for f in a['history'][:3]])
                bars=assemble(start,prices,c.news())
                for label,(metrics,model_path) in compare(bars).items():
                    print(label,'position differences',sum(x!=y for x,y in zip(path,model_path)))
                return
            time.sleep(min(180,max(5,(TOTAL_STEPS-len(prices))*.5+4)))
        except APIError as exc:
            print('Read failure',exc.status)
            if exc.status and exc.status<500 and exc.status!=429:
                raise
            time.sleep(15)

if __name__=='__main__':
    with Client(SERVER,getpass.getpass("Key: "),timeout=8,retries=1) as c:
        watch(c)
