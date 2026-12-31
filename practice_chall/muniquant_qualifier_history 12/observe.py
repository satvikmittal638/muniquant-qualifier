"""Challenge 12 read-only shadow replay. No order actions. Raw observations stay in memory."""
from __future__ import annotations
import getpass
import re
import time
from collections import defaultdict
from statistics import median
from my_bot import ROOT, SESSION_START, SERVER, TOTAL_STEPS, bar_date, history
from muniquant_client import Client, APIError
from shadow import compare, metrics


def check(m):
    if m["state"]=="ready":
        assert m.get("start_at")==SESSION_START
    elif m["state"]=="running":
        assert m["qualifier"]["bar"][:10]==str(bar_date(m["step"]))
    if (m.get("start_at") not in (None,SESSION_START) or m.get("total_steps")!=TOTAL_STEPS
            or m.get("profile")!="qualifier-2026-12"):
        raise RuntimeError("Unexpected session")


def assemble(start, prices, news):
    groups=defaultdict(list)
    for item in news:
        groups[(item.get('tradable_from_bar') or '')[:16]].append(item)
    bars=[]
    for step in range(len(prices)):
        stamp=f'{bar_date(step)} {8+step%12:02}:00'
        close=prices[step]
        bars.append((stamp,start,close,groups[stamp]))
        start=close
    return bars


def actual(bars):
    log=(ROOT/'session.log').read_text()
    events=re.findall(r'step=(\d+) (buy|sell) (\d+) fill=(\S+) fill_step=(\S+) mid=\S+ position=([+-]?\d+) target=\S+ (\d+)ms',log)
    changes=defaultdict(int)
    times=[]
    mismatch=0
    late=0
    missing=0
    slippage=0.
    for k,side,qty,fill,stamp,position,ms in events:
        delta=int(qty)*(1 if side=='buy' else -1)
        missing+=not stamp.isdigit()
        step=int(stamp) if stamp.isdigit() else int(k)
        late+=step!=int(k)
        times.append(int(ms))
        changes[step+1]+=delta
        if step<len(bars) and fill!='None':
            price=bars[step][2]
            expected=price*(1+.00025*(1 if delta>0 else -1))
            mismatch+=abs(float(fill)-expected)>.0051
            slippage+=(float(fill)-expected)*delta*25
    pos=0
    path=[]
    for i in range(len(bars)):
        pos+=changes[i]
        path.append(pos)
    if times:
        print('Orders, median ms, max ms, late, unstamped, extra cost vs unrounded fees',
              len(events),median(times),max(times),late,missing,round(slippage,4),"price mismatches",mismatch)
    return path


def report(start,prices,news,a):
    bars=assemble(start,prices,news)
    print('Observations',len(bars),'eligible headlines',sum(len(b[3]) for b in bars),
          'server', {k:a.get(k) for k in ['trades','equity','pnl','position','sharpe']})
    if not bars:
        return
    paths=compare(bars)
    pos=actual(bars)
    reference=paths['Deployed two orders'][1]
    print('Bar differences logged vs ideal two orders',sum(x!=y for x,y in zip(pos,reference)))
    print('Shadow returns %, trades, win %, hourly SR, max DD %, including hypothetical close at cutoff')
    for name,(row,_) in paths.items():
        print(name,*(round(x,6) for x in row))
    row=metrics(bars,pos)
    print('Reconstructed from log',*(round(x,6) for x in row))
    if len(bars)==TOTAL_STEPS:
        print('Server minus reconstruction USD',round(a['equity']-1e6-row[0]*10000,4))
        print('Completed trades',a.get('completed_trades'))
        print('Account fields',list(a))
        print('Bot fields',list(a.get('bot',{})))
        print('Fill fields',list((a.get('history') or [{}])[0]))


def watch(c):
    prices={}
    cursor=-1
    identity=None
    start=list(history())[-1][2]
    history_notice=False
    fills_seen=False
    while True:
        try:
            m=c.market()
            if identity is not None and m.get("state")=="ready":
                print("Lobby reset. Consult the saved result. Last observed bars",len(prices))
                return
            check(m)
            if m['state']=='ready':
                print('Read-only comparison armed. First check after 100 bars.')
                time.sleep(max(1,m['starts_in']+52))
                continue
            batch=c.ticks(since=cursor)
            if identity is None:
                identity=batch['round']
            assert identity==batch['round']
            ticks=batch.get('ticks',[])
            if not history_notice:
                print('Tick batch',list(batch),'reset',batch.get('reset'),'fields',list((ticks or [{}])[0]))
                history_notice=True
            for t in ticks:
                prices[t['step']]=t['mid']
            if not prices or min(prices)!=0 or max(prices)!=len(prices)-1:
                raise RuntimeError('Incomplete series, need snapshot. Count '+str(len(prices)))
            cursor=max([t['seq'] for t in ticks]+[cursor])
            news=c.news()
            a=c.account()
            server_fills=a.get("history") or []
            print("Latest server fills count",len(server_fills),"last step",server_fills[0]["step"] if server_fills else None)
            report(start,prices,news,a)
            if m['state']=='finished':
                print('Settled',m['state'],'market fields',list(m))
                return
            time.sleep(min(150,max(4,(TOTAL_STEPS-len(prices))*.5+2)))
        except APIError as exc:
            print('Read-only check failed',exc.status)
            if exc.status and exc.status<500 and exc.status!=429:
                raise
            time.sleep(15)


if __name__=='__main__':
    with Client(SERVER,getpass.getpass("Key: "),timeout=8,retries=1) as client:
        watch(client)
