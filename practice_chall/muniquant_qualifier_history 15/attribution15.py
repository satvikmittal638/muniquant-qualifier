"""Estimate P&L by active rule from the challenge 15 bot, with no order submission."""
from datetime import date
from collections import defaultdict
from my_bot import Strategy,BARS
from reconcile15 import local

def analyze(stamps,prices,news,live=False):
    group=defaultdict(list)
    for x in news:
        group[x["tradable_from_bar"][:16].replace("T"," ")].append(x)
    wanted={}
    if live:
        for step,qty in local():
            wanted[step+1]=wanted.get(step+1,0)+qty
    pos=0
    s=Strategy([prices[min(prices)]],adaptive=not live)
    labels=["Morning pair","Friday long","Monday short","Tuesday open","Tuesday later","Wednesday","Analyst short","RSI residual"]
    rows=[]
    for j,t in enumerate(stamps):
        for item in group[t]:
            s.on_headline(item)
        goal=s.on_bar(t)
        if live:
            pos+=wanted.get(j,0)
        else:
            pos=goal if j else 0
        if j+1 not in prices: continue
        if j not in prices:
            s=Strategy([prices[j+1]],adaptive=False)
            continue
        if (not live and j>=0) or (live and j>=396):
            wd=date.fromisoformat(t[:10]).weekday()
            paired=len(s.news.get(t[:10],{}))==2
            key=0 if paired else [2,3 if t[11:13]=="08" else 4,5,5,1][wd]
            a=[0]*8
            analyst=-int(s.short_left>0)
            if live:
                principal=goal-analyst
            else:
                rsi=s.rsi
                s.rsi=None
                principal=s.on_bar(t)-analyst
                s.rsi=rsi
            a[key]=principal
            a[6]=analyst
            a[7]=pos-sum(a)
            if not j: a=[0]*8
            assert abs(a[7])<=1,(j,a[7])
            # Actual delayed fill at step 1248 rather than 1247, another
            # order closing and reversing it on the same tick.
            if live and j==1248:
                assert a[3]==3
                a[3]=0
            rows.append((j,prices[j],prices[j+1],a))
        s.update(prices[j+1])
    def calc(data):
        pnl=[0.]*8
        prev=[0]*8
        for j,p,q,a in data:
            changes=[x-y for x,y in zip(a,prev)]
            total=sum(changes)
            aligned=[abs(x) if x*total>0 else 0 for x in changes]
            fees=25*p*.00025*abs(total)
            for k in range(8):
                pnl[k]+=25*(q-p)*a[k]-fees*aligned[k]/max(1,sum(aligned))
            if live and j==1249:
                # Extra 3 buys and 3 sells offset within the same bar.
                pnl[3]-=6*25*p*.00025
            prev=a
        assert sum(prev)==0 or not live
        if sum(prev):
            closing=[abs(x) if x*sum(prev)>0 else 0 for x in prev]
            for k in range(8):
                pnl[k]-=25*q*.00025*abs(sum(prev))*closing[k]/sum(closing)
        print(data[0][0],len(data),sum(data[0][3]),'net',round(sum(pnl),2),dict(zip(labels,[round(v,2) for v in pnl])))
    if live:
        print("First usable step",rows[0][0])
        for start in [396,840,960,1440,1560,1920]:
            calc([x for x in rows if x[0]>=start])
    else:
        calc(rows)
        calc(rows[-2040:])

def historical():
    from backtest15 import history
    bars,bytime=history()
    px={j:float(bar["open"]) for j,bar in enumerate(bars)}
    px[len(bars)]=float(bars[-1]["close"])
    analyze([b["timestamp"] for b in bars],px,[x for batch in bytime.values() for x in batch])

if __name__=="__main__":
    historical()

def retained_session(client):
    """Read only the completed challenge 15 session, never submit orders."""
    m=client.market()
    assert m.get("state")=="finished" and m["qualifier"]["bar"]==BARS[-1]
    assert client.account()["equity"]==1030738.50
    t=client.ticks()
    ticks=t.get("ticks") or client.ticks(since=t["seq"]-1999)["ticks"]
    prices={row["step"]+1:row["mid"] for row in ticks}
    assert all(i in prices for i in range(319,2041))
    analyze(BARS,prices,client.news(),True)
