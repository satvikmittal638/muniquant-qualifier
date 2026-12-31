"""Read-only check of challenge 10's own live session. Keep observations in memory."""
import getpass
from statistics import fmean, pstdev
from my_bot import BARS, SERVER, verify_market
from muniquant_client import Client, APIError


def summarize(ticks, fills, equity):
    # Match the cumulative account result before reporting a reconstructed ratio.
    # An order at the close of step k takes effect on the next price movement.
    if not ticks or not fills or not all(k in ticks for k in range(BARS)):
        print('Incomplete series',len(ticks),len(fills))
        return
    changes={}
    for f in fills.values():
        n=f.get('lots',f.get('qty',f.get('quantity',f.get('size'))))
        if not isinstance(n,(int,float)) or f.get('side') not in ('buy','sell'):
            print('Check fill format')
            return
        changes.setdefault(f['step'],[]).append((n if f['side']=='buy' else -n,f['price']))
    for offset in [0,-1]:
        prev=1_000_000
        cash=prev
        pos=0
        series=[]
        peak=prev
        worst=0
        for k in range(BARS):
            for n,price in changes.get(k-offset,[]):
                pos+=n
                cash-=n*price*25
            value=cash+pos*ticks[k]*25
            peak=max(peak,value)
            worst=min(worst,value/peak-1)
            series.append(value/prev-1)
            prev=value
        if pos==0 and abs(prev-equity)<1 and pstdev(series):
            print('Reconstruction with step offset',offset,'pnl',round(prev-1e6,2),
                  'hourly ratio',round(fmean(series)/pstdev(series),7),'worst DD %',round(worst*100,4))


def observe(client):
    ticks={}
    fills={}
    since=-1
    shown=False
    while True:
        try:
            m=client.market()
            verify_market(m)
            a=client.account()
            h=a.get('history') or []
            b=a.get('bot') or {}
            done=a.get('completed_trades')
            print(m.get('state'),m.get('step'),'team equity',a.get('equity'),'P&L',a.get('pnl'),
                  'completed',len(done) if isinstance(done,list) else done,
                  'bot active',b.get('active'),'lots',b.get('position'),'bot P&L',b.get('pnl'))
            if h and not shown:
                print('Fields',list(h[0]),list(b))
                shown=True
            for j,item in enumerate(h):
                ident=item.get('id') or item.get('fill_id') or repr(item)
                fills[ident]=item
            gap=client.ticks(since)
            for t in gap.get('ticks',[]):
                if isinstance(t.get('step'),int) and t['step']>=0:
                    ticks[t['step']]=t['mid']
            since=gap.get('seq',since)
            print('Cached in memory',len(ticks),'ticks',len(fills),'fills. Reset',gap.get('reset'))
            if m.get('state')=='finished':
                summarize(ticks,fills,a['equity'])
                break
        except APIError as exc:
            print('GET unavailable',exc.status)
        if input('Enter for another check or q to quit > ').strip()=='q':
            break


if __name__=='__main__':
    with Client(SERVER,getpass.getpass('Bot key: ').strip(),timeout=5,retries=1) as c:
        observe(c)
