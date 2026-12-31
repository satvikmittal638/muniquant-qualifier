"""Audit the second pasted note. Uses only challenge 15 CSVs, offline."""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, ttest_ind, ttest_1samp
from verify15 import (n,h,o,c,r,d,rd,wd,year,mon,tue,thu,fri,old,new,periods,inv,tp,
                      pub,both,trigger,fee,ix,N,D,H,hr,summary,score,signals,targets,rolling,days)

n["bucket"] = np.select([pub.between(8,11),pub.between(12,13),pub.between(14,18)],
                        ['morning','mid','pm'], default=n.window)
years=year.repeat(12)
engine=dict(signals())
rsi=engine['RSI 30/70 center exit']
calendar=engine['Fri-Mon']
current=next(targets())[1]
def indices(category,sentiment,window="pm"):
    return n.loc[(n.category==category)&(n.sentiment==sentiment)&(n.bucket==window),"bar"].to_numpy()


def active(t,length):
    starts=np.zeros(N)
    starts[t[t<N]]=1
    return pd.Series(starts).rolling(length,min_periods=1).max().to_numpy()


energy=indices("ENERGY_COSTS","negative")
physical=indices("PHYSICAL_DEMAND","positive")
ec=-active(energy,1)
pd6=active(physical,6)
pair12=active(trigger,12)
eod=np.zeros(N)
for t in trigger:
    eod[t:t//12*12+12]=1


def news():
    print("Pair marginal means, bp")
    print(np.round(r[trigger[:,None]+np.arange(20)].mean(axis=0)*1e4,2))
    group=n[(inv|tp)&n.day.isin(days[both])].groupby("day")
    for end in [trigger+11,trigger//12*12+11]:
        val=c[end]/o[trigger]-1
        print("Pair correlations for mean strength, time gap, TP first",np.round([
            np.corrcoef(val,f)[0,1] for f in [group.strength.mean(),
            (group.timestamp.max()-group.timestamp.min()).dt.total_seconds(),group.category.first()=="TRADE_POLICY"]],4))
    neg=n.category.isin(["INVENTORIES","TRADE_POLICY"]) & n.sentiment.eq("negative") & pub.between(8,11)
    print("Pair days with negative morning conflict",np.isin(days[both],n.day[neg]).sum())
    for day in range(5):
        i=trigger[wd[trigger//12]==day]
        print("Pair to close weekday",day,summary(c[i//12*12+11]/o[i]-1))
    for mask in [old,new]:
        i=days[mask&np.isin(days,n.day[inv])&~np.isin(days,n.day[tp])]
        print(year[mask][0],"Inventory alone noon-close",summary(c[i*12+11]/o[i*12+4]-1))
    pm=n[n.category.isin(["INVENTORIES","TRADE_POLICY"])&n.sentiment.eq("positive")&pub.between(14,18)]
    by=pm.groupby("day")
    j=by.bar.max()[by.category.nunique()==2].to_numpy()
    print("Afternoon pair",summary(c[j+11]/o[j]-1))
    checks=[]
    for key, frame in n.groupby(["category","sentiment","bucket"]):
        for k in [1,3,6,12]:
            i=frame.bar.to_numpy()
            i=i[i+k<=N]
            x=c[i+k-1]/o[i]-1
            t,p=ttest_1samp(x,0)
            checks.append((*key,k,len(i),x.mean()*1e4,t,p))
    results=pd.DataFrame(checks,columns=["category","direction","bucket","k","n","bp","t","p"])
    results["BH"]=false_discovery_control(results.p)
    print(results.sort_values("p").head(11).round(6).to_string(index=False))
    positive=indices("ENERGY_COSTS","positive")
    print("Energy negative vs positive Welch p",round(ttest_ind(r[energy],r[positive],equal_var=False).pvalue,4))
    for label,idx,k in [("Energy",energy,1),("Physical",physical,6)]:
        print(label,"by hour",[(j,round(1e4*(c[i+k-1]/o[i]-1).mean(),2))
                               for j in range(14,19) if len(i:=idx[hr[idx]==j-7])])
        print(label,"by year",[(y,round(1e4*(c[i+k-1]/o[i]-1).mean(),2))
                                for y in range(2021,2027) if len(i:=idx[years[idx]==y])])
    for mask in [old,new,year==2026,np.ones(D,bool)]:
        i=energy[mask[energy//12]]
        print("Energy short less fees",year[mask][0],summary(-r[i]-2*fee),"delay 1h",summary(-r[i+1]-2*fee))


def zrule(length,threshold):
    y=pd.Series(c)
    z=(y-y.rolling(length).mean())/y.rolling(length).std(ddof=0)
    pos=0
    w=np.zeros(N)
    for i,s in enumerate(z.to_numpy()[:-1]):
        if abs(s)>threshold:
            pos=-np.sign(s)
        elif s*pos>=0:
            pos=0
        w[i+1]=pos
    return w


def net(w):
    return w*r-abs(np.diff(w,prepend=0))*fee


def adaptive(lookback=120, costs=False, minbars=None):
    x=net(rsi) if costs else rsi*r
    trail=pd.Series(x).rolling(lookback*12,min_periods=minbars).sum().shift(1)
    return rsi*np.sign(trail.fillna(0).to_numpy())


def checks():
    for m in [old,new]:
        x=np.log1p(rd[m])
        print("VR",year[m][0],[round(np.convolve(x,np.ones(k),'valid').var()/k/x.var(),3) for k in [5,120]])
    for L in [1500,1650,1800,1950,2100]:
        for level in [1,1.25,1.5,1.75]:
            w=zrule(L,level)
            print("Long-horizon z",L,level,np.round([score(net(w)[m.repeat(12)]) for m in periods],2),
                  "annual positive", sum(net(w)[years==y].sum()>0 for y in range(2021,2027)))
    for lookback in [60,90,100,110,120,130,140,150,180]:
        for usefees in [False,True]:
            w=adaptive(lookback,usefees)
            print("RSI sign flip",lookback,usefees,np.round([score(net(w)[m.repeat(12)]) for m in periods],2))
    print("Mon-Tue raw return correlation",np.round([np.corrcoef(rd[m&mon],rd[np.roll(m&mon,1)])[0,1] for m in periods],4))
    print("18h signal",round(np.corrcoef(c[9::12]/o[::12]-1,r[10::12])[0,1],4))
    print("Daily lag 15 raw, net weekday", [round(np.corrcoef(x[15:],x[:-15])[0,1],4) for x in
          [rd,rd-pd.Series(rd).groupby(wd).transform("mean").to_numpy()]])
    spec=np.abs(np.fft.rfft(r-r.mean())[1:])**2
    print("Periodogram peak / mean",round(spec.max()/spec.mean(),3))
    print("Spread vs 1/sqrt(volume)",round(np.corrcoef(h.avg_spread_usd,1/np.sqrt(h.volume_lots))[0,1],4))
    macro=n.bar[n.category.eq("MACRO")].to_numpy()
    macro=macro[macro+1<N]
    print("Macro first and second hour",summary(r[macro]),summary(r[macro+1]))


def simulate(w,first=0,last=N,clip=40):
    # Idealized reference, with unlimited clips in the same bar by default.
    # Rebalance only on target fraction changes or to finish an adjustment.
    eq=1e6
    pos=goal=trades=big=0
    prev=0
    ret=np.empty(last-first)
    for j in range(first,last):
        frac=0 if j==first else w[j]
        if frac!=prev:
            goal=int(np.sign(frac))*min(20,int(abs(frac)*eq//(o[j]*25*(1+np.sign(frac)*fee))))
            prev=frac
        qty=max(-clip,min(clip,goal-pos))
        big+=int(abs(qty)>5)
        trades+=int(pos!=0 and pos*(pos+qty)<=0)
        pos+=qty
        dx=25*(pos*(c[j]-o[j])-abs(qty)*fee*o[j])
        if j==last-1 and pos:
            dx-=25*abs(pos)*c[j]*fee
            trades+=1
        ret[j-first]=dx/eq
        eq+=dx
    return score(ret),trades,round((eq/1e6-1)*100,2),big


def models():
    z=zrule(1800,1.5)
    a=adaptive()
    for name, w in [("Pair EOD",eod),("Pair 12",pair12),("FriMon",calendar),("Energy",ec),
                    ("Physical",pd6),("Z1800",z),("RSI120",a),("RSI120 net",adaptive(costs=True)),
                    ("18h",np.sign(c[9::12]/o[::12]-1).repeat(12)*(hr==10))]:
        yield name,w
    for exitname,sig in [("12",pair12),("close",eod)]:
        base=.6*sig+.5*calendar
        for name,s in [("A",base),("C",base+.25*z),("D",base+.3*a),("E",base+.35*ec+.35*pd6)]:
            yield name+exitname,np.clip(s,-1,1)


def portfolios():
    print("Fraction strategies. SR170 full, late, min, median, mean trades per replay, full net %, changes >5, 9 disjoint")
    for name,w in models():
        full,_,ret,big=simulate(w)
        late=simulate(w,days[new][0]*12)[0]
        v=np.array([simulate(w,N-i*H,N-(i-1)*H)[:2] for i in range(9,0,-1)])
        print(name,np.round([full,late,v[:,0].min(),np.median(v[:,0]),v[:,1].mean(),ret,big],2),np.round(v[:,0],2))
    print("One 5-lot clip per hour, full, late, min, median, completed trades, net %")
    for name,w in models():
        if name not in ("A12","D12","Aclose","Dclose"):
            continue
        full,_,ret,_=simulate(w,clip=5)
        late=simulate(w,days[new][0]*12,clip=5)[0]
        v=np.array([simulate(w,N-i*H,N-(i-1)*H,clip=5)[:2] for i in range(9,0,-1)])
        print(name,np.round([full,late,v[:,0].min(),np.median(v[:,0]),v[:,1].mean(),ret],2))
    print("Same rolling one-clip simulations as base bot. Min, p10, median, last 351 median, disjoint, count of improved disjoint SR170")
    raw=(4*eod+2*calendar).clip(-5,5)
    vol=np.sqrt(pd.Series(r*r).rolling(60).mean().shift().to_numpy()[::12]).repeat(12)
    reduced=np.where(vol>.004,np.sign(raw)*np.ceil(abs(raw)/2),raw)
    for name,w in [("Base",current),("4/2 additive",raw),("4/2 vol",reduced),
                   ("Constant pair",np.where(eod,4,current)),("Flat on Mon pair",np.where(mon.repeat(12)&(eod>0),0,current)),
                   ("plus EC",current+ec),("plus PD",current+pd6),("plus EC/PD",current+ec+pd6),
                   ("plus Z1800",current+zrule(1800,1.5)),("plus RSI120",current+adaptive()),
                   ("plus RSI120 net",current+adaptive(costs=True))]:
        sr,ret,trades=rolling(np.clip(w,-5,5))
        dis=sr[::-170][::-1]
        if name=="Base":
            ref=dis
        print(name,np.round([sr.min(),np.percentile(sr,10),np.median(sr),np.median(sr[-351:])],3),np.round(dis,2),sum(dis>ref))


if __name__=="__main__":
    news()
    checks()
    portfolios()
