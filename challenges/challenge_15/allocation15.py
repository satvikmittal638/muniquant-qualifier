"""Independent sizing interpretation and tests of the two later notes."""
import numpy as np
import pandas as pd
from new_notes15 import (rsi,short,base,eod,solo,o,c,r,d,n,h,wd,ix,year,hr,prev,pre,month,rms,fee,days,
                        old,new,N,ew,weights,gross,score,rolling,zrule,simulate,Y,summary,forward,events)
from interactions15 import path
from deep_checks15 import active
from scipy.stats import ttest_1samp
from threadpoolctl import threadpool_limits

def alternative():
    # Interpret 8/6/4/4/3/3/3 as pair, Tuesday open, Mon H2, Fri, Tue rest, solo policy, AR.
    # Include netting, multiple order caps, and an equity check on every bar.
    tuesday=(wd==1)
    legs=np.array([eod,(hr==0)&(tuesday&(prev<0)).repeat(12),
                   -((wd==0)&(month>=7)).astype(float).repeat(12),(wd==4).repeat(12),
                   -((hr>0)&(tuesday&(pre[::12]>0)).repeat(12)).astype(float),solo,short])
    print('Pair, Tuesday open, Monday H2, Friday, Tuesday rest, solo policy, AR')
    for z in [old,new]:
        i=z.repeat(12)
        profit=legs*r-fee*abs(np.diff(legs,axis=1,prepend=0))
        print('Net bp per active hour',np.round(1e4*profit[:,i].sum(1)/abs(legs[:,i]).sum(1),3))
        first=profit[:,i].mean(1)
        second=(profit[:,i]**2).mean(1)
        print('Mean divided by uncentered second moment, normalized to pair=8',
              np.round(8*first/second/(first[0]/second[0]),3))
    def replay(w,first,last,cap=10):
        eq=1e6
        prev=0
        peak=eq
        dd=0
        hits=0
        values=[]
        for i in range(first,last):
            target=0 if i==first else w[i]
            size=min(20,int(eq/(25*o[i]*(1+fee))))
            hits+=abs(target)>size
            clipped=max(-size,min(size,target))
            qty=max(-cap,min(cap,clipped-prev))
            prev+=qty
            delta=25*((c[i]-o[i])*prev-abs(qty)*fee*o[i])
            if i==last-1: delta-=25*abs(prev)*fee*c[i]
            values.append(delta/eq)
            eq+=delta
            peak=max(peak,eq)
            dd=max(dd,1-eq/peak)
        return score(values),100*(eq/1e6-1),100*dd,hits
    print('Full, early, late, min and median disjoint SR, total %, DD%, cap attempts, desired changes >10')
    v=ew(36)[::12].repeat(12)
    vv=np.clip((.0035/np.nan_to_num(v,nan=.0035))**2,.25,1.5)
    bal=np.array([8,6,4,4,3,3,3])
    train=np.array([8,16.6,10.9,2.6,6.1,4.7,4.1])
    for name,w in [('bot',base),('balanced step',np.rint((bal@legs)*np.where(v>.004,.5,1))),
       ('balanced inv',np.rint((bal@legs)*vv)),('balanced inv + z',np.rint((bal@legs)*vv)+zrule(1800,1.5)),
       ('early weights',np.rint((train@legs)*np.where(rms.repeat(12)>.004,.5,1))),
       ('bot x2',base*2),('bot x3',base*3)]:
        a,ret,dd,hits=replay(w,0,N)
        b=replay(w,36,days[new][0]*12)[0]
        e=replay(w,days[new][0]*12,N)[0]
        s=rolling(w,10)[0][::-170]
        print(name,np.round([a,b,e,min(s),np.median(s),ret,dd,hits,sum(abs(np.diff(w))>10)],3))

def risk():
    # For each stress, keep the actual path, orders and fees. Remove the average
    # signed gross cash flow on the bars where the adjustment changes exposure.
    inc_r=base-np.clip(weights(adapt=False)+short,-5,5)
    inc_a=base-weights()
    signflip=np.clip(np.clip(weights(adapt=False)-np.sign(gross)*rsi,-5,5)+short,-5,5)
    def remove(delta):
        effect=delta*25*(c-o)
        return effect[delta!=0].mean()*(delta!=0)
    print('Fixed dollar stress on original path. Full SR, worst and median disjoint, last')
    for name,w,z in [('bot',base,0),('AR centered',base,remove(inc_a)),('RSI centered',base,remove(inc_r)),
                     ('both centered',base,remove(inc_r)+remove(inc_a)),('RSI sign flip',signflip,0),
                     ('RSI sign flip + AR centered',signflip,remove(inc_a))]:
        def test(start):
            pos=w[start:].copy()
            pos[0]=0
            cash=25*((c[start:]-o[start:])*pos-abs(np.diff(pos,prepend=0))*fee*o[start:])
            cash[-1]-=25*abs(pos[-1])*c[-1]*fee
            if np.ndim(z): cash[1:]-=z[start+1:]
            eq=1e6+np.r_[0,cash.cumsum()[:-1]]
            return score(cash/eq)
        def segment(j):
            idx=slice(N-j*2040,N-(j-1)*2040)
            pos=w[idx].copy()
            pos[0]=0
            cash=25*((c[idx]-o[idx])*pos-abs(np.diff(pos,prepend=0))*fee*o[idx])
            cash[-1]-=25*abs(pos[-1])*c[idx][-1]*fee
            if np.ndim(z): cash[1:]-=z[idx][1:]
            eq=1e6+np.r_[0,cash.cumsum()[:-1]]
            return score(cash/eq)
        sr=[segment(j) for j in range(1,10)]
        print(name,np.round([test(0),min(sr),np.median(sr),sr[0]],3))
    print('Wed afternoon',summary(c[11::12][wd==2]/o[6::12][wd==2]-1))
    for z in [old,new]:
        print('Mon H2 and Fri last hour',summary(r[11::12][z&(wd==0)&(month>=7)]),summary(r[11::12][z&(wd==4)]))
    for z in [year==2025,year==2026]:
        print('AR fixed 5d threshold',year[z][0],summary(forward(12)[events[z[events//12]]]))
    print('RSI(14) active start 2025 through July 10')
    m=(Y==2025)&(h.timestamp<'2025-07-11').to_numpy()
    print('Hours negative mode, total, standalone, as portfolio, without',sum(gross[m]<0),sum(m),
          *[round(simulate(v,m)['sr'],3) for v in [np.sign(gross)*rsi,base,np.clip(weights(adapt=False)+short,-5,5)]])

def more():
    newsbar=np.isin(ix,n.bar)
    elapsed=ix-np.maximum.accumulate(np.where(newsbar,ix,-10))
    s=n.loc[(n.category=='SUPPLY_DISRUPTION')&(n.sentiment=='negative')&n.timestamp.dt.hour.between(14,18),'day'].to_numpy()
    sd=np.isin(ix//12,s)
    no_pair_no_sd=(eod==0)&~sd
    print('Quiet >=3h raw',summary(r[elapsed>=3]))
    for m in [Y>0,Y>=2025]:
        a=m&no_pair_no_sd
        print('Conditional excess vs same no-pair/no-SD population',summary(r[a&(elapsed>=3)]-r[a].mean()))
    print('RSI specs: standalone full and late, portfolio full and late')
    for length in [10,14,21]:
        diff=pd.Series(c).diff()
        u,v=diff.clip(lower=0),-diff.clip(upper=0)
        for z in [u,v]:
            z.iloc[length]=z.iloc[1:length+1].mean()
            z.iloc[:length]=np.nan
        ratio=u.ewm(alpha=1/length,adjust=False).mean()/v.ewm(alpha=1/length,adjust=False).mean()
        x=(100-100/(1+ratio)).to_numpy()
        for lo in [25,30,35]:
            pos=np.zeros(N)
            for j in range(1,N):
                a=x[j-1]
                pos[j]=1 if a<=lo else -1 if a>=100-lo else 0 if (a-50)*pos[j-1]>=0 else pos[j-1]
            trail=pd.Series(pos*r).rolling(1440).sum().shift().fillna(0).to_numpy()
            part=pos*np.sign(trail)
            w=np.clip(np.clip(weights(adapt=False)+part,-5,5)+short,-5,5)
            print(length,lo,np.round([simulate(k,m)['sr'] for k in [part,w] for m in [Y>0,Y>=2025]],3))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        alternative()
        risk()
        more()
