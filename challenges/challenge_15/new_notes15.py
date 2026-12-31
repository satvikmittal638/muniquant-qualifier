"""Audit the strength / EWMA note and the RSI / execution note offline."""
import numpy as np
import pandas as pd
from scipy.stats import beta,kstest,ttest_ind,ttest_1samp,false_discovery_control
from interactions15 import (n,h,d,c,o,r,rd,N,D,ix,hr,wd,year,month,days,old,new,mon,tue,thu,fri,prev,pre,events,
    short,trigger,solo,weights,rms,eod,active,forward,path,fee,score,rolling,replay,summary)
from deep_checks15 import rsi,zrule
from my_bot import Strategy,seed,BARS
from research15 import simulate,base,Y,W
from robustness15 import paired,moving,ci
from threadpoolctl import threadpool_limits
years=range(2021,2027)
ew=lambda k: np.sqrt(pd.Series(np.log1p(r)**2).ewm(halflife=k,adjust=False).mean().shift().to_numpy())
gross=pd.Series(rsi*r).rolling(1440).sum().shift().fillna(0).to_numpy()

def strengths():
    x=n.strength
    fitted=beta.fit(x,floc=0,fscale=1)
    ks=kstest(x,'beta',args=fitted)
    print('Beta fit, nominal KS, lag 1',fitted,ks,x.autocorr())
    rng=np.random.default_rng(1597)
    ref=[]
    for _ in range(499):
        v=np.round(rng.beta(*fitted[:2],size=len(x)),3).clip(.00001,.99999)
        fit=beta.fit(v,floc=0,fscale=1)
        ref.append(kstest(v,'beta',args=fit).statistic)
    print('Rounded composite null bootstrap upper p',(1+sum(z>=ks.statistic for z in ref))/500)
    for length in [1,3,12]:
        t=n.bar.to_numpy()
        good=t+length<=N
        signed=np.where(n.sentiment=='positive',1,-1)[good]
        ret=forward(length)[t[good]]*1e4
        print(length,'equal width bins, signed bp then magnitude')
        print(pd.DataFrame(dict(signed=ret*signed,mag=abs(ret))).groupby(np.floor(x[good].to_numpy()*4)).mean().round(3).to_string())
    z=n[n.category.isin(['INVENTORIES','TRADE_POLICY']) & (n.sentiment=='positive') & n.timestamp.dt.hour.between(8,11)]
    strength=z.groupby('day').strength.sum().loc[trigger//12].to_numpy()
    print('Pair strength thirds',np.round([((c[trigger[j]//12*12+11]/o[trigger[j]])-1).mean()*1e4 for j in np.array_split(np.argsort(strength),3)],2))
    sel=n[(n.category=='ANALYST_RESEARCH')&(n.sentiment=='negative')&n.bar.isin(events)]
    x=sel.strength.to_numpy()
    y=forward(12)[sel.bar.to_numpy()]
    print('AR at .4',summary(y[x<.4]),summary(y[x>=.4]),ttest_ind(y[x>=.4],y[x<.4],equal_var=False))
    # Strength lift beyond the unweighted sentiment, measured on complete days.
    # Training-only linear projection of overlapping signals. Weekly scores on residuals.
    tests=[]
    for cat,g in n.groupby('category'):
        i=g.bar.to_numpy()
        sign=np.where(g.sentiment=='positive',1.,-1.)
        raw=np.bincount(i,sign,minlength=N)[:N]
        val=np.bincount(i,sign*g.strength,minlength=N)[:N]
        for k in (1,3,6,12,24,60,'08'):
            def form(v):
                return pd.Series(v).rolling(k,min_periods=1).sum().to_numpy() if k!='08' else v*(hr==0)
            u,v=form(raw),form(val)
            a=np.column_stack([np.ones(N),u])
            b=np.linalg.lstsq(a[Y<2025],v[Y<2025],rcond=None)[0]
            w=v-a@b
            for length in (1,12):
                out=forward(length)
                result=[]
                for z in [old,new]:
                    ok=z.repeat(12)&(ix+length<=(days[z][-1]+1)*12)
                    weekly=np.bincount((ix[ok]//12+1)//5,weights=w[ok]*out[ok])
                    weekly=weekly[((days[z][0]+1)//5):]
                    result.append(ttest_1samp(weekly,0))
                tests.append((cat,k,length,result[0].statistic,result[1].statistic,result[1].pvalue))
    print('Residual strength tests, number, minimum late raw p and BH, strongest',len(tests),
          min(t[-1] for t in tests),min(false_discovery_control([t[-1] for t in tests])),min(tests,key=lambda v:v[-1]))

def target(v):
    return np.clip(np.clip(v+np.sign(gross)*rsi,-5,5)+short,-5,5)

def line(label,w):
    sr,ret,trades=rolling(w,10)
    jan=sr[[days[year==y][0] for y in years]]
    def replay0(m):
        return simulate(w,m)
    x=replay0(ix>=0)
    print(label,np.round([x['sr'],replay0(old.repeat(12))['sr'],replay0(new.repeat(12))['sr'],sr[-1],sr[::-170].min(),
         np.median(sr[::-170]),min(jan),np.mean(jan),min(sr),np.median(sr),x['net'],x['dd'],abs(np.diff(w)).sum()],3))

def exposure():
    print('Label: full, early, late, last, disjoint min/median, Jan min/mean, rolling min/median, net %, DD %, lots changed')
    for key,w in [('running',base),('no AR',weights()),('no RSI',np.clip(weights(adapt=False)+short,-5,5)),
              ('neither',weights(adapt=False)),('no Wed',np.clip(weights(wed_size=0)+short,-5,5)),
              ('no scaling',target(weights(threshold=1,adapt=False))),('add OU',np.clip(base+zrule(1800,1.5),-5,5))]:
        line(key,w)
    bullish=fri&(prev>=0)
    f=fri.repeat(12).astype(float)
    delayed=f.copy()
    delayed[bullish.repeat(12)&(hr==0)]=0
    line('Fri',f)
    line('Fri conditional',delayed)
    w=weights(adapt=False)
    w[(delayed!=f)]=0
    line('bot with Fri delay',target(w))
    for m in [old,new,year>0]:
        a=r[::12][m&fri&(prev<0)]
        b=r[::12][m&fri&(prev>=0)]
        print('Friday',summary(a),summary(b),round(ttest_ind(a,b,equal_var=False).pvalue,4))
    y=np.log1p(r)
    fwd=np.sqrt(pd.Series(y*y).rolling(12).mean().shift(-11).to_numpy())
    full=weights(adapt=False,threshold=1)
    for k in [12,24,36,48,60,96,'box']:
        v=ew(k) if k!='box' else rms.repeat(12)
        print(k,'volatility r',np.round([np.corrcoef(v[m],fwd[m])[0,1] for m in [(hr==0)&(ix>=60)&z.repeat(12) for z in [year>0,old,new]]],4))
        s=v[::12].repeat(12)
        line(str(k)+' step',target(np.where(s>.004,np.sign(full)*np.ceil(abs(full)/2),full)))
        if k==36:
            for label,scale in [('day',s),('hour',v)]:
                size=np.clip((.0035/np.nan_to_num(scale,nan=.0035))**2,.25,1.50)
                line('36 inverse '+label,target(np.rint(full*size)))
    print('Analyst one-sample raw two-sided and Bonferroni x486')
    nonoverlap=[]
    for t in events:
        if not nonoverlap or t>=nonoverlap[-1]+12:
            nonoverlap.append(t)
    for z in [events,nonoverlap]:
        p=ttest_1samp(forward(12)[z],0).pvalue
        print(len(z),p,min(1,p*486))

def oscillations():
    live=Strategy(seed())
    print('First target, gross, RSI signal, 5d move, RMS',live.on_bar(BARS[0]),sum(live.rsi.returns),live.rsi.signal,c[-1]/c[-61]-1,np.sqrt(np.mean(np.log1p(r[-60:])**2)))
    crossings=ix[1:][gross[1:]*gross[:-1]<0]
    print('Crossings',len(crossings),h.timestamp.iloc[crossings].dt.date.value_counts().head().to_dict())
    print('2025 positive mode starts',h.timestamp[(Y==2025)&(gross>0)].min(),
          'last negative',h.timestamp[(Y==2025)&(gross<0)].max())
    m,ids=moving(Y>=2021)
    ref=paired(base,m,ids)
    for z in [0,.005,.01,.015,.02,.025,.03,.035,.04,.05,.06,.1]:
        v=rsi*np.where(abs(gross)>z,np.sign(gross),0)
        w=np.clip(np.clip(weights(adapt=False)+v,-5,5)+short,-5,5)
        print(z,'instant reversals / changes / turnover',sum(v[1:]*v[:-1]<0),sum(v[1:]!=v[:-1]),sum(abs(np.diff(v))), 'paired delta CI',ci(paired(w,m,ids)-ref))
        line('band '+str(z),w)
    print('RSI standalone and incremental SR170 by year')
    for y in years:
        m=Y==y
        print(y, np.round([simulate(v,m)['sr'] for v in [rsi*np.sign(gross),base,np.clip(weights(adapt=False)+short,-5,5)]],3))
    print('Asymmetry clipping count',sum((weights(adapt=False)+rsi*np.sign(gross)>5)&(short<0)))
    for k in [2,3]:
        w=base*k
        cap=np.floor(1e6/(25*o*(1+fee)))
        print('Multiple',k,'max nominal, would breach on flat 1M',max(abs(w)*o*25),sum(abs(w)>cap),'changes >10',sum(abs(np.diff(w))>10))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        strengths()
        exposure()
        oscillations()
