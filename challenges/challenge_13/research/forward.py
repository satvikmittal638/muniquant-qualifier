"""Roll training windows to the next non-overlapping 170-day evaluation.
Only labels that precede the first validation open participate in ranking.
"""
from data13 import *
from selection import ideas, size
import sys
sys.path.insert(0,str(BASE))
from backtest import replay,history

def rank_rules(p,lo,hi):
    # Close every training block on its own final tick. Use a dollar return
    # ranking proxy with full hourly second moment before cost, net numerator.
    u=p[:,lo:hi].astype(np.float32)
    price=D.open.to_numpy()[lo:hi].astype(np.float32)
    mv=(D.close-D.open).values[lo:hi].astype(np.float32)
    var=((H.close-H.open).values.reshape(-1,12)[lo:hi]**2).sum(1).astype(np.float32)
    # The first order cannot arrive until the first close.
    delta=H.close.values[12*lo]-H.open.values[12*lo]
    price[0]+=delta
    mv[0]-=delta
    var[0]-=delta**2
    flips=(u[:,1:]!=0)&(u[:,1:]*u[:,:-1]<=0)
    nt=flips.sum(1)+(u[:,0]!=0)
    turnover=abs(np.diff(u,axis=1,prepend=np.zeros((len(u),1),'f')))@price
    cost=(turnover+abs(u[:,-1])*D.close.iloc[hi-1])*.00025
    denom=np.sqrt(np.maximum((u*u)@var,1e-9))
    gross=u@mv
    return np.where(nt>=8,(abs(gross)-cost)/denom,-np.inf),np.where(gross<0,-1,1)

def forward():
    rows=[]
    data=history()
    psmall=[];pwide=[]
    descriptions=[]
    # Enumerate without deduplicating or pruning using future observations.
    # A fixed clip guarantees each reversal fits a single order, in either polarity.
    masks=((np.arange(1,32)[:,None] >> W)&1).astype(np.int8)
    for name,raw in ideas():
        for label in ('linear','short3','long3','equal','short','long'):
            limits=(-2,3) if label=='long3' else (-3,2)
            p=np.clip(size(raw,label),*limits).astype(np.int8)*masks
            if '(1, 1, -1)' in name or 'all signed' in name:
                psmall.extend(range(len(descriptions),len(descriptions)+31))
            descriptions.extend(f'{name} {label} mask={i}' for i in range(1,32))
            pwide.append(p)
    # The ancient signal competes for selection on exactly the same terms.
    descriptions.append('Tuesday only')
    pwide.append(T[None,:])
    pwide=np.vstack(pwide)
    small=np.asarray(psmall)
    print('candidates',len(pwide),'restricted',len(small))
    for offset in FOLDS[2:]:
        block=slice(offset,offset+170)
        def save(name,p,rule='',training=np.nan):
            rows.append(dict(start=str(D.date.iloc[offset].date()),model=name,rule=rule,
                             train_stat=training,**metrics(p,offset)))
        q=replay(data,offset)
        rows.append(dict(start=q['start'],model='deployed',rule='fixed policy + detector',
                         net_pct=q['return_pct'],trades=q['trades'],win_pct=q['hit_pct'],
                         hourly_sr=q['hourly_sharpe'],risk_scaled=q['scaled_2040'],
                         dd_pct=q['max_dd_pct'],cost_usd=q['fees']))
        save('fixed recent rule',P[block])
        save('Tuesday only',T[block])
        for lookback in [170,340]:
            hi=offset
            lo=hi-lookback
            scores=[];signs=[]
            for j in range(0,len(pwide),1000):
                a,b=rank_rules(pwide[j:j+1000],lo,hi)
                scores.extend(a); signs.extend(b)
            scores=np.asarray(scores)
            for name,subset in [('broad',np.arange(len(pwide))),('energy',small)]:
                winner=subset[np.argmax(scores[subset])]
                pos=pwide[winner,block]*signs[winner]
                save(f'{name} {lookback}',pos,
                     f'{signs[winner]:+d} {descriptions[winner]}',scores[winner])
    out=pd.DataFrame(rows)
    print(out.pivot(index='start',columns='model',values='hourly_sr').round(3).to_string())
    print(out[out.start>='2025-01-01'][['start','model','rule','train_stat','net_pct','hourly_sr']].round(4).to_string(index=False))
    out.to_csv(OUT/'walk_forward.csv',index=False)

if __name__=='__main__':forward()
