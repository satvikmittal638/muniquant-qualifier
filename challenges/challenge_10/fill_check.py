"""Read-only check for missed or delayed fills on this team's challenge 10 run."""
from collections import Counter
import getpass
from my_bot import SERVER, Strategy, verify_market, bar_at
from muniquant_client import Client


def check(c):
    m=c.market()
    verify_market(m)
    ticks=c.ticks(-1)['ticks']
    a=c.account()
    history=a['history']
    print(m['state'],m['step'],a['equity'],'steps',len(ticks),'history',len(history))
    if not ticks or not history:
        return
    print('tick keys',list(ticks[0]),'history range',history[-1]['step'],history[0]['step'])
    closes={e['step']:e['mid'] for e in ticks}
    matches=Counter()
    for f in history:
        mid=f['price']/(1+(.00025 if f['side']=='buy' else -.00025))
        for offset in [-2,-1,0,1,2]:
            if abs(mid-closes.get(f['step']+offset,0))<.02:
                matches[offset]+=1
    print('price alignment',matches)
    if not matches:
        return
    offset=matches.most_common(1)[0][0]
    bot=Strategy(2461.5)
    expected={}
    actual={}
    wanted={}
    current=0
    for f in reversed(history):
        actual[f['step']+offset]=f['position']
    low=max(ticks[0]['step']+12 if ticks[0]['step']>0 else 0,history[-1]['step']+offset if len(history)>=100 else 0)
    high=min(ticks[-1]['step']-1,m['step']-1)
    wrong=[]
    by=Counter()
    n=Counter()
    fills=0
    for t in ticks:
        i=t['step']
        q=dict(bar=bar_at(i),next_bar=bar_at(i+1))
        target=bot.on_bar(dict(t,qualifier=q,recovered=False))
        if i in actual:
            current=actual[i]
        if target is None or i<low or i>high:
            continue
        if current!=target:
            wrong.append((i,target,current))
        if i in actual:
            fills+=1
        pnl=25*current*(closes[i+1]-closes[i])
        by[current]+=pnl
        n[current]+=1
    print('step range',low,high,'order ticks',fills,'disagreements',len(wrong),wrong[:10])
    print('held lots, bars, gross change',[(k,n[k],round(by[k],1)) for k in sorted(n)])


if __name__=='__main__':
    with Client(SERVER,getpass.getpass('Bot key: ').strip(),timeout=5,retries=1) as c:
        check(c)
