"""Independent stress tests and risk forecasts for challenge 15. No API calls."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research15 import (features,simulate,combined,ROOT,base,Y,W,wd,year,month,hr,days,ix,N,D,H,
    pre,roll,shift,r,logr,weights,short,rms,week,train,valid,later,allbars,fee,o,c,score,eod,rolling,n,summary)
from critique15 import overlay
from scipy.stats import spearmanr,ttest_ind

saved=pd.read_csv(ROOT/'feature_screen.csv',index_col='name')
panel={name:saved.loc[name,'dir']*w.astype(float) for family,name,w in features() if name in saved.index}
assert len(saved)==len(panel)
picks=['Mon close','Thu 14h drift','ANALYST_RESEARCH conflict 12h','Mon prev tail','pair lag 5d first 12h',
       'Thu 09h drift','Tue open','Thu 11h votes','2 sigma 3h hold 12']

def audit():
    print('Training top decile and positive later incremental counts')
    top=saved.nlargest(round(len(saved)/10),'early_add')
    print(len(top),sum(top.late_add>0),len(saved),sum(saved.late_add>0))
    print('Median changes among top decile',top[['early_add','check_add','late_add']].median().round(4).to_dict())
    print('Number full, late gross family-wise p below 5%',sum(saved.all_FWER<.05),sum(saved.late_FWER<.05))
    # Expanding selection. Direction and rank recomputed from earlier years only.
    # Portfolio design itself has been studied across all years, so this is a replay.
    for y in [2024,2025,2026]:
        fit=(Y>=2021)&(Y<y)
        test=Y==y
        ref=simulate(base,fit)['sr']
        out=simulate(base,test)['sr']
        results=[]
        for name,v in panel.items():
            u=v if simulate(v,fit)['gross'].sum()>=0 else -v
            results.append((simulate(combined(u),fit)['sr']-ref,name,u))
        results.sort(key=lambda t:-t[0])
        print('Expanding pick for',y,results[0][1],round(results[0][0],3),
              'held year change',round(simulate(combined(results[0][2]),test)['sr']-out,3),
              'top 10 changes',np.round([simulate(combined(u),test)['sr']-out for _,_,u in results[:10]],3))
    print('Yearly incremental SR, doubled cost late delta, delayed one bar late delta, disjoint wins')
    s=rolling(base,10)[0][::-170]
    for name in picks:
        v=panel[name]
        print(name,np.round([simulate(combined(v),Y==y)['sr']-simulate(base,Y==y)['sr'] for y in range(2021,2027)]+[
             simulate(combined(v),later,cost,lag)['sr']-simulate(base,later,cost,lag)['sr']
             for cost,lag in [(fee*2,0),(fee,1)]],3),sum(rolling(combined(v),10)[0][::-170]>s))

def parts(x):
    # Pair all strategies on the same contiguous weeks, using complete weeks only.
    return x.reshape(-1,60)

def paired(w,m,draws):
    xx=simulate(w,m)['ret']
    xx=parts(xx)
    nobs=draws.shape[1]*60
    sums=xx.sum(1)[draws].sum(1)
    s2=(xx*xx).sum(1)[draws].sum(1)
    return np.sqrt(H)*sums/np.sqrt(nobs*s2-sums**2)

def complete(mask):
    start,end=ix[(W==0)&(hr==0)&mask][0],ix[(W==4)&(hr==11)&mask][-1]
    return (ix>=start)&(ix<=end)

def moving(mask,length=4):
    m=complete(mask)
    nw=m.sum()//60
    rng=np.random.default_rng(15360+length)
    ids=rng.integers(0,nw-length+1,(5000,int(np.ceil(nw/length))))
    return m,(ids[:,:,None]+np.arange(length)).reshape(len(ids),-1)[:,:nw]

def ci(x):
    return np.round(np.percentile(x,[2.5,50,97.5]),3)

def robust():
    print('Paired block-bootstrap changes, 2025-26. 95% interval with 1, 4 and 8-week moving blocks')
    for k in (1,4,8):
        m,ids=moving(later,k)
        ref=paired(base,m,ids)
        for name in picks[:5]:
            print(k,name,ci(paired(combined(panel[name]),m,ids)-ref))
    # Testing incremental Sharpe using the influence function of sample mean/sd.
    # Common four-week multipliers across the 519 strategies preserve covariance.
    def influence(x):
        z=(x-x.mean())/x.std()
        return np.sqrt(H)*(z-.5*(x.mean()/x.std())*(z*z-1))
    m=complete(later)
    b=simulate(base,m)['ret']
    ref=influence(b)
    diffs=[]
    shocks=[]
    for name in saved.index:
        trial=simulate(combined(panel[name]),m)['ret']
        diffs.append(score(trial)-score(b))
        shocks.append(np.add.reduceat(influence(trial)-ref,np.arange(0,len(trial),240))/len(b))
    x=np.array(shocks).T
    se=np.linalg.norm(x,axis=0)
    z=np.array(diffs)/se
    rng=np.random.default_rng(155)
    sim=np.abs(rng.choice([-1.,1.],(10000,len(x)))@(x/se))
    prob=((sim.max(1)[:,None]>=np.abs(z)).sum(0)+1)/10001
    t=pd.DataFrame({'delta':diffs,'block_se':se,'z':z,'max_p':prob},index=saved.index)
    print('Late incremental SR, four-week multiplier approximation, positive family-wise p < .05',
          sum((z>0)&(prob<.05)))
    print(t.nlargest(5,'delta').round(4).to_string())
    print(t.loc[picks[:5]].round(4).to_string())
    t.to_csv(ROOT/'incremental_tests.csv',float_format='%.7g')

def subgroups():
    print('Mon close signed short gross returns by era and half, excluding observed pairs')
    for time in [train|valid,later]:
        for half in (month<=6,month>=7):
            i=ix[time&(W==0)&(hr==11)&half.repeat(12)&(eod==0)]
            print(Y[i[0]],month[i[0]//12],summary(-r[i]))
    print('Mon drift slope reversal. Gross final hour by sign of 08-19 return')
    for time in [train|valid,later]:
        i=ix[time&(W==0)&(hr==11)]
        pos=o[i]>o[i-11]
        print(summary(r[i[pos]]),summary(r[i[~pos]]),ttest_ind(r[i[pos]],r[i[~pos]],equal_var=False))
    print('Conflict news after removing known analyst rally short exposure')
    conflict=panel['ANALYST_RESEARCH conflict 12h']
    for w in (conflict,conflict*(short==0),np.maximum(conflict,0),np.minimum(conflict,0)):
        print(np.round([simulate(w,m)['sr'] for m in [train,valid,later]]+
              [simulate(combined(w),m)['sr']-simulate(base,m)['sr'] for m in [train,valid,later]],3))
    # Placebo for five-day post-pair shorts. Match day-of-week by shifting whole weeks.
    print('Short after prior pair. Calendar weeks lag, standalone and incremental SR')
    for k in range(1,9):
        full=-shift(eod[11::12],k*5).repeat(12)
        print(k,np.round([simulate(full,m)['sr'] for m in [train,valid,later]]+
              [simulate(combined(full),m)['sr']-simulate(base,m)['sr'] for m in [train,valid,later]],3))

def forecasts():
    # Log daily realized variance on yesterday, prior week and prior month.
    # Refit each January using only earlier years. Duan smearing uses training residuals.
    rv=(logr.reshape(D,12)**2).mean(axis=1)
    lag=np.stack([shift(roll(rv,k)/k) for k in (1,5,20)],axis=1)
    pred=np.zeros(D)
    level=np.zeros(D)
    for y in range(2022,2027):
        tr=(year<y)&(days>=20)
        test=year==y
        level[test]=rv[tr].mean()
        x=np.column_stack([np.ones(D),np.log(lag.clip(1e-10))])
        b=np.linalg.lstsq(x[tr],np.log(rv[tr]),rcond=None)[0]
        pred[test]=np.exp(x[test]@b)*np.mean(rv[tr]/np.exp(x[tr]@b))
    return rv,lag[:,1],pred,level

def risk_rules():
    rv,v5,forecast,avg=forecasts()
    print('Vol forecasts, QLIKE losses (smaller is better), rank correlation')
    for y in range(2022,2027):
        z=year==y
        def loss(v):
            ratio=rv[z]/v[z]
            return (ratio-np.log(ratio)-1).mean()
        print(y,np.round([loss(x) for x in [avg,v5,forecast]]+[spearmanr(rv[z],forecast[z]).statistic],4))
    s=np.where(forecast>0,np.sqrt(forecast),np.sqrt(v5))
    u=weights(adapt=False,threshold=1)
    candidates={'bot':base}
    def adjust(x):
        return np.clip(np.clip(x+overlay,-5,5)+short,-5,5)
    candidates['no scaling']=adjust(u)
    candidates['HAR half']=adjust(np.where((s>.004).repeat(12),np.sign(u)*np.ceil(abs(u)/2),u))
    for label,sig in [('5d',np.sqrt(v5)),('HAR',s)]:
        for power in (1,2):
            factor=((.0035/np.maximum(.0001,sig))**power).clip(.4,1.25)
            candidates[label+' inverse '+str(power)]=adjust(np.rint(factor.repeat(12)*u))
    print('Risk method, SR 2022-26, 2025-26, 2022..26 annual, 2022-26 net %, DD %')
    for name,w in candidates.items():
        a=simulate(w,Y>=2022)
        print(name,np.round([a['sr'],simulate(w,later)['sr']]+[simulate(w,Y==y)['sr'] for y in range(2022,2027)]+[a['net'],a['dd']],3))
    print('Risk forecast quintile observed RMS, bp, 2022-26')
    ok=year>=2022
    for g in np.array_split(days[ok][np.argsort(s[ok])],5):
        print(len(g),np.round(1e4*np.sqrt([forecast[g].mean(),rv[g].mean()]),2))
    return candidates

if __name__=='__main__':
    with threadpool_limits(limits=1):
        audit()
        robust()
        subgroups()
        risk_rules()
