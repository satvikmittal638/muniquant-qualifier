"""Check the fourth note using challenge 15 training data only, without network access."""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, ttest_ind
from verify15 import (n,h,d,o,c,r,rd,N,D,H,ix,days,year,old,new,wd,pub,hr,both,
                      has_prod,thu,fri,mon,tue,trigger,fee,summary,rolling,score)
from deep_checks15 import active, eod
from critique15 import weights, replay, rms, prev, month

def bars(cat, sentiment="negative", bucket=None):
    match = n.category.eq(cat) & n.sentiment.eq(sentiment)
    if bucket is not None:
        match &= n.bucket.eq(bucket)
    return n.loc[match,"bar"].to_numpy()

def count(t):
    return np.bincount(t[t<N]//12,minlength=D)

def demean(x):
    return x-pd.Series(x).groupby(wd).transform("mean").to_numpy()

def move(k):
    return np.r_[np.full(k,np.nan),o[k:]/o[:-k]-1]

def forward(k):
    return np.r_[c[k-1:]/o[:N-k+1]-1,np.full(k-1,np.nan)]

def stat(x):
    return x.mean()/x.std(ddof=1)*np.sqrt(len(x))

def report(x):
    return np.round([x.mean(), stat(x)],3)

def rounded(items):
    return np.round(items,3)

def annual(z,ret):
    return np.round([ret[z[year[z//12]==y]].mean()*1e4 for y in range(2021,2027)],2)

def split(z,ret):
    return np.round([ret[z[mask[z//12]]].mean()*1e4 for mask in (old,new)],2)

codes=sum((count(bars(cat,sent,"morning"))>0)*bit
          for cat,b in [("INVENTORIES",1),("TRADE_POLICY",4)]
          for sent,bit in [("positive",b),("negative",b*2)])
assert np.array_equal(both,codes==5)
solo=(codes==4).repeat(12)&(hr>=4)
ar=bars("ANALYST_RESEARCH")
pre=move(60)
post=forward(12)
rally=(pre>.01)&np.isfinite(post)
events=ar[ar<N]
events=events[rally[events]]
# Live signal uses only the backward window, even at the very end of history.
eligible=ar[ar<N]
short=-active(eligible[pre[eligible]>.01],12)
vol=d.volume_lots.to_numpy()
lots=demean(vol)
spread=demean(h.avg_spread_usd.to_numpy().reshape(-1,12).mean(1))
v0=demean(h.volume_lots.to_numpy()[::12])
noon=c[11::12]/o[4::12]-1
weeks=(days+1)//5
week=weeks.repeat(12)

def structure():
    print("Day state: n, volume and spread (weekday-adjusted mean, t), full day and noon-close bp, noon splits and annual")
    for k,name in [(0,"neither"),(5,"IP+TP"),(4,"TP"),(10,"IN+TN"),(6,"IN+TP"),(1,"IP")]:
        z=codes==k
        print(name,z.sum(),report(lots[z]),report(spread[z]),report(1e4*rd[z]),report(1e4*noon[z]),
              rounded([1e4*noon[z&m].mean() for m in (old,new)]),
              rounded([1e4*noon[z&(year==y)].mean() for y in range(2021,2027)]))
    print("States",np.unique(codes),"IP+TP lag, same and lead lots",*[report(lots[days[both]+j]) for j in (-1,0,1)])
    print("Opening volume anomaly",report(v0[both]),"hourly spread vs inverse sqrt lots",
          round(np.corrcoef(h.avg_spread_usd,h.volume_lots**-.5)[0,1],4))
    print("All nonempty news streams with Fano < .8 on first tradable day. p(any), mean, max, Fano")
    for key,g in n.groupby(["category","sentiment","bucket"]):
        x=count(g.bar.to_numpy())
        f=x.var()/x.mean()
        if f<.8:
            print(key,rounded([(x>0).mean(),x.mean(),x.max(),f]))
    distractors=[count(bars(ca,se,bu)) for ca,se,bu in [
        ("PRODUCTION","negative","pre_open"),("PRODUCTION","positive","after_close"),
        ("SUPPLY_DISRUPTION","negative","after_close"),("SUPPLY_DISRUPTION","negative","pre_open"),
        ("SUPPLY_DISRUPTION","positive","pm")]]
    distractors.append(count(n.loc[(n.window=="intraday")&(n.category=="PRODUCTION")&(n.sentiment=="positive"),"bar"].to_numpy()))
    print("Six other streams, max absolute count correlation",np.max(abs(np.corrcoef(distractors)-np.eye(6))))
    sd=count(bars("SUPPLY_DISRUPTION","negative","pm"))>0
    print("Early incl Dec 2020 vs late. Thu production absent vs present, Welch test")
    for mask in (~new,new):
        x=rd[mask&thu&~has_prod]
        y=rd[mask&thu&has_prod]
        print(summary(x),summary(y),rounded(ttest_ind(x,y,equal_var=False)))
        z=sd&mask
        last=r[11::12]
        print("19h SD difference vs other days and Welch t",rounded([1e4*(last[z].mean()-last[mask&~sd].mean()),
              ttest_ind(last[z],last[mask&~sd],equal_var=False).statistic]))
        print("SD day, 19h, volume and 19h lots",summary(rd[z]),summary(r[11::12][z]),
              report(lots[z]),report(demean(h.volume_lots.to_numpy()[11::12])[z]))
    rv=pd.Series(r.reshape(-1,12).std(axis=1))
    print("Hourly skew, excess kurtosis, daily std lag-1,20",rounded([pd.Series(r).skew(),pd.Series(r).kurt(),rv.autocorr(1),rv.autocorr(20)]))

def analyst():
    print("Lookback, all bars above 1%, negative analyst subset, early/late and yearly means")
    for length in (48,60,72):
        z=(move(length)>.01)&np.isfinite(post)
        j=ar[ar<N]
        j=j[z[j]]
        print(length,summary(post[z]),summary(post[j]),split(j,post),annual(j,post))
    for lo,hi in [(-np.inf,-.01),(-.01,0),(0,.01),(.01,np.inf)]:
        z=(pre>lo)&(pre<=hi)&np.isfinite(post)
        j=ar[ar<N]
        j=j[z[j]]
        print("Range",lo,hi,"event bp, excess vs mean of all",summary(post[j]),summary(post[j]-post[z].mean()))
    z=bars("ANALYST_RESEARCH","positive")
    z=z[z<N]
    print("Positive after rally",summary(post[z[rally[z]]]))
    for label,z in [("overnight",events%12==0),("intraday",events%12!=0)]:
        print(label,summary(post[events[z]]),annual(events[z],post))
    print("By weekday",rounded([post[events[wd[events//12]==j]].mean()*1e4 for j in range(5)]))
    print("First 18 marginal hourly means",rounded(r[events[:,None]+np.arange(18)].mean(axis=0)*1e4))
    print("First 18 cumulative means",rounded([forward(k)[events].mean()*1e4 for k in range(1,19)]))
    unique=np.unique(events)
    disjoint=[]
    for t in unique:
        if not disjoint or t>=disjoint[-1]+12:
            disjoint.append(t)
    print("Unique entries",summary(post[unique]),"non-overlap",summary(post[disjoint]))
    for z in [unique,unique[~(thu&~new)[unique//12]],unique[~((thu|np.roll(thu,-1))&~new)[unique//12]]]:
        print("All / drop earlier Thu / drop earlier Wed and Thu",summary(post[z]))
    # Leave-event-out calendar control, matched on weekday, trading hour and period.
    groups=hr+12*wd.repeat(12)+60*new.repeat(12)
    control=rally & ~np.isin(ix,events)
    reference=np.bincount(groups[control],post[control],minlength=120)/np.bincount(groups[control],minlength=120)
    residual=post[unique]-reference[groups[unique]]
    print("Minus matched non-event rally bars",summary(residual))
    print("Welch overnight vs intraday",ttest_ind(post[unique[unique%12==0]],post[unique[unique%12!=0]],equal_var=False))

def volatility():
    print("Raw gross directional event return by RMS (lagged log RMS at day open or AR entry, low then high): n, mean bp, mean/std")
    for key,z,x in [("pair",trigger,c[trigger//12*12+11]/o[trigger]-1),
           ("Mon",days[mon&(month>=7)]*12,-rd[mon&(month>=7)]),
           ("Fri",days[fri]*12,rd[fri]),
           ("Tue08",days[tue&(prev<0)]*12,r[::12][tue&(prev<0)]),
           ("Tue09",days[tue&(pre[::12]>0)]*12+1,-(c[11::12]/o[1::12]-1)[tue&(pre[::12]>0)]),
           ("AR",events,-post[events])]:
        v=rms[z//12]
        if key=="AR":
            v=np.sqrt(pd.Series(np.log1p(r)**2).rolling(60).mean().shift().to_numpy()[z])
        print(key,*[rounded([len(y),y.mean()*1e4,y.mean()/y.std(ddof=1)]) for y in [x[~(v>.004)],x[v>.004]]])


def contrast(z,sel,y):
    """Difference in average outcome, as a sum of weekly contributions."""
    a=z&sel
    b=z&~sel
    center=y[z].mean()
    return (np.bincount(week[a],y[a]-center,minlength=week[-1]+1)/a.sum() -
            np.bincount(week[b],y[b]-center,minlength=week[-1]+1)/b.sum())

def search_check():
    # Fixed-sample robustness diagnostic. Each draw flips whole Monday-Friday blocks.
    # Center by the pooled mean under the null. Use the same signs across the family.
    rows={}
    for (category,sent),frame in n.groupby(["category","sentiment"]):
        sel=np.isin(ix,frame.bar)
        for length in (48,60,72):
            prior=move(length)
            for cutoff in (.005,.01,.015):
                for hold in (6,12,18):
                    y=forward(hold)
                    valid=np.isfinite(prior+y)
                    z=valid&(prior>cutoff)
                    rows[category,sent,length,cutoff,hold]=contrast(z,sel,y)
    key=("ANALYST_RESEARCH","negative",60,.01,12)
    j=list(rows).index(key)
    g=np.stack(list(rows.values()),axis=1)
    norm=np.sqrt((g*g).sum(axis=0))
    obs=abs(g.sum(axis=0))/norm
    rng=np.random.default_rng(1524)
    signs=rng.choice([-1.,1.],(5000,g.shape[0]))
    sim=abs(signs@g)/norm
    p=(1+(sim>=obs-1e-12).sum(axis=0))/(len(signs)+1)
    adj=false_discovery_control(p)
    print("Search across",len(rows),"event / control contrasts; AR bp, abs weekly statistic, two-sided p, BH, max statistic p")
    print(1e4*g[:,j].sum(),obs[j],p[j],adj[j],(1+(sim.max(axis=1)>=obs[j]).sum())/(len(signs)+1))
    subset=[k[:2]==key[:2] for k in rows]
    print("Within AR negative variants max statistic p",(1+(sim[:,subset].max(axis=1)>=obs[j]).sum())/(len(signs)+1))
    valid=np.isfinite(pre+post)
    sel=np.isin(ix,ar)
    interaction=g[:,j]-contrast(valid&~rally,sel,post)
    selection(rows,key)
    print("Incremental AR contrast after rally minus otherwise bp and two-sided weekly p",
          1e4*interaction.sum(),(1+(abs(signs@interaction)>=abs(interaction.sum())).sum())/(len(signs)+1))

def path(w,rate=fee):
    w=w.astype(float).copy()
    w[0]=0
    assert abs(w).max()<=5 and abs(np.diff(w)).max()<=10
    pnl=25*(w*(c-o)-rate*o*abs(np.diff(w,prepend=0)))
    pnl[-1]-=25*rate*c[-1]*abs(w[-1])
    eq=1e6+np.r_[0,np.cumsum(pnl)]
    return pnl/eq[:-1],eq

def permutation(w):
    x,_=path(w)
    sums=np.bincount(week,x)
    signs=np.random.default_rng(1515).choice([-1.,1.],(5000,len(sums)))
    return (1+(signs@sums>=sums.sum()-1e-12).sum())/5001

def variants():
    base=weights()
    # Keep same lot limits and first bar flat throughout. Combine by netting.
    print("Label, SR170 full / early / late, worst & median disjoint, rolling min / p05 / median, min trades, net %, drawdown %, weekly one-sided p")
    for name,w in [("before AR",base),("AR alone",short),("solo TP alone",solo*1.),
           ("+solo TP",base+solo),("+AR",base+short),("+AR overnight",base-active(events[events%12==0],12)),
           ("+AR intraday",base-active(events[events%12!=0],12)),("+both",base+solo+short),
           ("+AR delayed",base+np.r_[0,short[:-1]]),("no reduction",weights(threshold=1.)),
           ("selective",np.where((eod>0)|(tue.repeat(12)&(hr>0)),weights(threshold=1.),base))]:
        w=np.clip(w,-5,5)
        x,eq=path(w)
        sr,ret,trades=rolling(w,10)
        m=days[new][0]*12
        assert np.isclose(score(x),replay(w,cap=10)[0])
        print(name,rounded([score(x),replay(w,36,m,10)[0],replay(w,m,N,10)[0],
             np.min(sr[::-170]),np.median(sr[::-170]),sr.min(),np.percentile(sr,5),np.median(sr),trades.min(),
             100*(eq[-1]/1e6-1),100*max(1-eq/np.maximum.accumulate(eq))]),round(permutation(w),5))
        print("  disjoint",rounded(sr[::-170][::-1]),"rolling positive",sum(ret>0),"of",len(ret),
              "Jan-start min,mean",rounded([func([sr[days[year==y][0]] for y in range(2021,2027)]) for func in [min,np.mean]]))
    print("Sensitivity of adding one short lot after downgrades. Each row shows SR170 by threshold 0, .5, 1, 1.5, 2, 3 percent")
    for length in (36,48,60,72,84):
        for hold in (6,12,18):
            z=ar[ar<N]
            print(length,hold,rounded([score(path(np.clip(base-active(z[move(length)[z]>cutoff],hold),-5,5))[0])
                                      for cutoff in (0,.005,.01,.015,.02,.03)]))

def selection(rows,key):
    print("Retrospective fixed 60 / 1% / 12 screen. Rank by absolute weekly contrast out of 18, signed bp")
    for m in (old,new):
        candidates=[]
        for (ca,se),frame in n.groupby(["category","sentiment"]):
            x=contrast(rally&m.repeat(12),np.isin(ix,frame.bar),post)
            candidates.append((abs(x.sum())/np.linalg.norm(x),ca,se,x.sum()*1e4))
        candidates.sort(reverse=True)
        j=next(i for i,k in enumerate(candidates) if k[1:3]==key[:2])
        print(year[m][0],j+1,candidates[j])
    # Rebuild each training contrast using only forward changes known by the cutoff.
    selections={k[:2]:np.isin(ix,bars(*k[:2])) for k in rows}
    for size,keys in [(18,[k for k in rows if k[2:]==key[2:]]),(486,list(rows))]:
        print("Expanding selection universe",size)
        for y in range(2023,2027):
            end=days[year==y][0]*12
            best=-1
            for k in keys:
                ca,se,L,q,horizon=k
                valid=(move(L)>q)&(ix+horizon<=end)
                x=contrast(valid,selections[k[:2]],forward(horizon))
                z=abs(x.sum())/np.linalg.norm(x)
                if z>best:
                    chosen,direction,best=k,np.sign(x.sum()),z
            ca,se,L,q,horizon=chosen
            test=(move(L)>q)&(year.repeat(12)==y)&(ix+horizon<=days[year==y][-1]*12+12)&selections[chosen[:2]]
            print(y,chosen,"direction",direction,"signed forward bp",summary(direction*forward(horizon)[test]))

def more_checks():
    base=weights()
    revised=np.clip(base+short,-5,5)
    print("Base and revised, SR170, cost and delay sensitivity")
    for delay in [0,1,2]:
        for rate in [fee,fee*2]:
            print(delay,rate,rounded([score(path(np.roll(w,delay)*(ix>=delay),rate)[0]) for w in (base,revised)]))
    # Paired resampling of five-day blocks of hourly equity changes. Keep flat hours.
    x,y=[path(w)[0] for w in (base,revised)]
    a=np.random.default_rng(159).integers(0,(N-48)//60,size=(5000,34))
    def resample(z):
        blocks=z[48:48+60*((N-48)//60)].reshape(-1,60)
        total=blocks.sum(axis=1)[a].sum(axis=1)
        sq=(blocks**2).sum(axis=1)[a].sum(axis=1)
        return total/np.sqrt(sq-total**2/H)
    change=resample(y)-resample(x)
    print("Paired block draws, fraction better and p05, median, p95",np.mean(change>0),rounded(np.percentile(change,[5,50,95])))
    # Approximate removing mean AR gross P&L with prices and base trades held fixed.
    gross=25*(revised-base)*(c-o)
    shock=gross.sum()/np.count_nonzero(revised-base)
    print("Fixed-path removing incremental mean gross dollars",score(y-(revised!=base)*shock/path(revised)[1][:-1]))
    drop=(hr>0)&(r<-.0075)&(ix<N-3)
    with_news=ix[drop&np.isin(ix,n.bar)]
    without=ix[drop&~np.isin(ix,n.bar)]
    print("Drop next bar with news",summary(r[with_news+1]),"without",summary(r[without+1]))
    macro=bars("MACRO","positive")
    macro=macro[macro<N-1]
    b=macro[r[macro]>.003]
    print("Macro next bar",summary(r[b+1]),"all rallies",summary(r[1:][r[:-1]>.003]))
    for name,w in [("Bounce 1",active(with_news+1,1)),("Bounce 3",active(with_news+1,3)),("Macro",-active(b+1,1))]:
        print(name,"SR170, worst disjoint, p",rounded([score(path(w)[0]),rolling(w,10)[0][::-170].min(),permutation(w)]))
    am=o[6::12]/o[::12]-1
    pm=c[11::12]/o[6::12]-1
    for m in (thu,thu&~new,thu&(year==2025),thu&(year==2026)):
        print("Thu signed PM bp, Welch positive vs nonpositive AM t",summary(pm[m]*np.sign(am[m])),
              round(ttest_ind(pm[m&(am>0)],pm[m&(am<=0)],equal_var=False).statistic,3))

def extra_tests():
    from itertools import combinations, product
    # Event starts when the second of two distinct categories is first tradable
    # and the other was tradable during this bar or either of the preceding two.
    pairs=[]
    for a,b in combinations(sorted(n.category.unique()),2):
        for x,y in product(["positive","negative"],repeat=2):
            i,j=bars(a,x),bars(b,y)
            cross=((active(i,3)>0)&np.isin(ix,j))|((active(j,3)>0)&np.isin(ix,i))
            for length in (1,3,6,12):
                z=ix[cross&(ix+length<=N)]
                if len(z)<20:
                    continue
                v=forward(length)[z]
                from scipy.stats import ttest_1samp
                pairs.append((ttest_1samp(v,0).pvalue,a,x,b,y,length,len(z),1e4*v.mean()))
    pairs.sort()
    adj=false_discovery_control([p[0] for p in pairs])
    print("3-bar cross-category tests, N and BH <.05",len(pairs),sum(adj<.05))
    for j in range(min(5,len(pairs))):
        print(pairs[j],adj[j])
    sleeves=np.array([eod,solo,-(mon&(month>=7)).repeat(12).astype(float),fri.repeat(12),
              (hr==0)&(tue&(prev<0)).repeat(12),-((hr>0)&(tue&(pre[::12]>0)).repeat(12)).astype(float),short])
    cor=np.corrcoef(sleeves*r)
    print("7 gross sleeves, largest absolute correlation",np.max(abs(cor-np.eye(7))))
    print(rounded(cor))
    from critique15 import overlay
    base=weights(adapt=False,threshold=1.)
    inv=np.clip(.0035/np.where(np.isfinite(rms),rms,.0035),.4,1.25).repeat(12)
    for label,w in [("uniform",weights()),("selective",np.where((eod>0)|(tue.repeat(12)&(hr>0)),weights(threshold=1.),weights())),
                    ("inv-vol",np.clip(np.rint(base*inv)+overlay,-5,5)),("unscaled",weights(threshold=1.))]:
        w=np.clip(w+short,-5,5)
        sr=rolling(w,10)[0]
        print("Sizing plus AR",label,"Full, 2021-24, 2025-26, worst disjoint, worst rolling, median",
              rounded([score(path(w)[0]),replay(w,36,days[new][0]*12,10)[0],replay(w,days[new][0]*12,N,10)[0],
                       sr[::-170].min(),sr.min(),np.median(sr)]))
    # Center gross returns on pair bars, maintaining exposure and charging normal fees.
    w=np.clip(weights()+short,-5,5)
    ret,eq=path(w)
    pair=eod>0
    gross=25*w*(c-o)
    print("Center gross P&L on pair bars, fixed equity denominators, SR170",
          score(ret-pair*gross[pair].mean()/eq[:-1]))
    print("One clip only, SR170, >5 changes, return",replay(w,cap=5))
    print("Two clips, SR170, >5 changes, return",replay(w,cap=10))

if __name__=="__main__":
    structure()
    analyst()
    volatility()
    search_check()
    variants()
    more_checks()
    extra_tests()
