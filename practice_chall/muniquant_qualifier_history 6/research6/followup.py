"""Retrospective checks of the five hypotheses supplied for Challenge 6.
No network. Signals are indexed by the first open where a fill can occur.
"""
from audit import (N,T,P,D,R,O,C,W,E,Q,old,base,v5,prev,mom2,bot,lag,sr,bpnl,event,avg,
                   strength,first,n,d,h,OUT,eligible,folds,bootstrap,match,candidates)
import numpy as np
import pandas as pd
from itertools import product
from scipy.stats import t as student

split = int((d.date < "2025-05-01").sum())
H=np.arange(len(h))
prices=np.r_[P[0],C.ravel()]
day=H//12
def past(k):
 x=O.ravel()
 return 1e4*(x/lag(x,k,np.nan)-1)
def fwd(k):
 return np.r_[1e4*(prices[k:]/prices[:-k]-1),np.full(k-1,np.nan)]
def cc(x,y):
 j=np.isfinite(x+y)
 return np.corrcoef(x[j],y[j])[0,1]
def at(code):
 return first[(n.code==code)&(first<len(h))]
def mask(code):
 return np.isin(H,at(code))
macro=mask("MAC_in_p")
era=[day<split, day>=split]

pre,post=era
ap=O.ravel()
cp=C.ravel()
core=base[day]
step=H%12
wd=W[day]
yr=d.date.str[:4].to_numpy()[day]
def daily(q):
    return np.asarray(q)[day]
def rising(k):
    return np.nan_to_num(np.sign(past(k))).astype(int)
def pulse(trigger,side,duration,same_day=False):
    last=np.maximum.accumulate(np.where(trigger,H,-1000))
    valid=(H-last<duration)
    if same_day:
        valid &= last//12==day
    return np.where(valid,np.asarray(side)[np.maximum(last,0)],0).astype(int)
def mtrade(k=6,j=6,cut=1,slots=macro,same_day=False,scaled=True):
    x=past(k)
    gate=cut*v5[day]*np.sqrt(k) if scaled else cut*100
    return pulse(slots&(abs(x)>=gate),np.sign(x),j,same_day)
def blend(q,ref=core):
    # Retain the live limits and ensure even reversals take one clip.
    return np.clip(q+ref,-3,2).astype(int)
def threshold(q,x):
    return np.where(abs(q)>=x,np.sign(q),0).astype(int)
def signals():
    mac=mtrade()
    trend=threshold(np.nan_to_num(past(24))/(np.sqrt(24)*v5[day]),1)
    anchor=np.where(P>2800,-1,np.where(P<2400,1,0))
    every=np.where(Q,-2,0)
    th=np.where(W==3,np.sign(prev),0)
    return {'Live':core,'Policy all days':daily(every),'Policy Wed-Fri':daily(every*eligible),
            'Thursday sign':daily(th),'Thursday sized':daily(np.where(W==3,np.rint(prev/100).clip(-2,2),0)),
            'Macro sign':mtrade(cut=0),'Macro 1 SD':mac,'24h sign':rising(24),'24h 1 SD':trend,
            'Anchor band':daily(anchor),'Add macro':blend(mac),'Add 24h':blend(trend),
            'Add Thu':blend(daily(th)),'Add anchor':blend(daily(anchor)),
            'Only macro on flat':np.where(core==0,mac,core),
            'Only 24h on flat':np.where(core==0,trend,core)}
def paths(q,l=0,u=N,cost=2.5,delay=0):
    # Flat until the first tick. Order made on the preceding tick, optionally delayed.
    a = np.asarray(q[l*12:u*12],dtype=int).copy()
    a[0]=0
    if delay: a=lag(a,delay)
    close=cp[12*l:12*u]
    op=ap[12*l:12*u]
    change=np.diff(a,append=0)
    assert np.max(abs(change))<=5
    fee=25*cost/1e4
    pnl=(close-op)*25*a - abs(change)*close*fee
    eq=1e6+pnl.cumsum()
    start=np.r_[1e6,eq[:-1]]
    assert np.all(np.abs(a)*25*op<=start) and np.max(abs(a))<=20
    ret=pnl/start
    return ret,pnl,a
def analyse(q,l=0,u=N,cost=2.5,delay=0):
    r,pnl,a=paths(q,l,u,cost,delay)
    pos=np.sign(a)
    opens=np.where((pos!=0)&(pos!=lag(pos)))[0]
    ends=np.where((pos!=0)&(pos!=np.r_[pos[1:],0]))[0]
    assert len(opens)==len(ends) and np.all(ends>=opens)
    # Reassign entry costs at the preceding close, splitting reversal fees.
    equity=np.r_[0,pnl.cumsum()]
    op=ap[12*l:12*u]
    entry_fees=op*abs(a)*25*cost/1e4
    trades=equity[ends+1]-equity[opens]-entry_fees[opens]+np.r_[entry_fees,0][ends+1]
    assert abs(trades.sum()-pnl.sum())<1e-4
    eq=1e6+equity
    output={'net':pnl.sum()/1e4,'sr':sr(r),'dd':100*(1-(eq/np.maximum.accumulate(eq)).min()),
            'trades':len(trades),'win':100*(trades>0).mean() if len(trades) else 0,'actions':int(np.count_nonzero(np.diff(a,append=0)))}
    for top in [3,5]:
        b=a.copy()
        for v in np.argsort(-trades)[:top]:
            if trades[v]>0:b[opens[v]:ends[v]+1]=0
        dif=np.diff(b,append=0)
        pnl2=(cp[12*l:12*u]-op)*25*b-abs(dif)*cp[12*l:12*u]*25*cost/1e4
        output[f'sr_ex{top}']=sr(pnl2/(1e6+np.r_[0,pnl2[:-1].cumsum()]))
    return output

def rolling(q,delay=0,cost=2.5):
    # Start every trading day. Each row resets the account and carries public
    # signal history, but no position or order. No fill before the first tick.
    p=np.asarray(q,dtype=int)
    cols=[]
    blocks=np.arange(N-170+1)
    for start in range(0,len(blocks),64):
        sub=blocks[start:start+64]
        ix=sub[:,None]*12+np.arange(2040)[None,:]
        a=p[ix]
        a[:,0]=0
        if delay:
            a=np.roll(a,delay,axis=1)
            a[:,:delay]=0
        delta=abs(np.diff(a,axis=1,append=np.zeros((len(sub),1))))
        op,cl=ap[ix],cp[ix]
        pnl=(cl-op)*25*a-25*cost/1e4*delta*cl
        e=1e6+np.cumsum(pnl,axis=1)
        prior=np.column_stack([np.full(len(sub),1e6),e[:,:-1]])
        assert np.max(delta)<=5 and np.all(abs(a)*25*op<=prior)
        ret=pnl/prior
        s=np.sign(a)
        cnt=np.sum((s!=0)&(s!=np.roll(s,1,axis=1)),axis=1)
        sharp=np.sqrt(2040)*ret.mean(1)/np.maximum(ret.std(1),1e-12)
        cols.append(pd.DataFrame({'day':sub,'date':d.date.iloc[sub].values,
                                  'net':(e[:,-1]-1e6)/1e4,'sr':sharp,'trades':cnt}))
    return pd.concat(cols,ignore_index=True)

def rank(qs,verbose=True):
    tab=[]
    for name,q in qs.items():
        met = analyse(q)
        row={'name':name,**met}
        for label,l,u in [('early',0,split),('late',split,N),('recent',N-170,N)]:
            m=analyse(q,l,u)
            row[label]=m['sr']
            if label=='late':
                row['late_ex5']=m['sr_ex5']
        row['double']=analyse(q,cost=5)['sr']
        row['delay']=analyse(q,delay=1)['sr']
        row['both_late']=analyse(q,split,N,cost=5,delay=1)['sr']
        tab.append(row)
    result=pd.DataFrame(tab).set_index('name')
    if verbose: print(result.round(3).to_string())
    return result

def tables(qs,label):
    results=rank(qs)
    results.to_csv(OUT/(label+'_stress.csv'))
    frames=[]
    leave=[]
    for name,q in qs.items():
        frame=rolling(q)
        frame['name']=name
        frames.append(frame)
        r,pnl,p=paths(q)
        for year in np.unique(yr):
            ix=yr!=year
            keep=p.copy()
            keep[~ix]=0
            alt=paths(keep)[0]
            leave.append([name,year,sr(alt[ix]),sr(r[~ix])])
    combined=pd.concat(frames,ignore_index=True)
    combined.to_csv(OUT/(label+'_rolling.csv'),index=False)
    pd.DataFrame(leave,columns=['name','omitted','rest_sr','year_sr']).to_csv(OUT/(label+'_years.csv'),index=False)
    for region in [combined,combined[combined.day>=split]]:
        print(region.groupby('name').agg({'sr':['min','median','max'],'trades':['min','median'],'net':['min','median']}).round(2))
    for label2,idx in [('all',H>=0),('late',post)]:
        ret=pd.DataFrame({name:paths(q)[0][idx] for name,q in qs.items()})
        ret.corr().to_csv(OUT/(label+'_'+label2+'_corr.csv'))

if __name__=='__main__':
    match()
    np.testing.assert_allclose(bpnl(base)[0],paths(core)[0])
    assert analyse(core)['trades']==417 and round(analyse(core)['win'],2)==64.03
    tables(signals(),'five')
