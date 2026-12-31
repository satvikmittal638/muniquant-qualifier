"""Attempt to falsify the supplied generator using Challenge 11 observations only."""
from deep_check import (n,h,Y,VW,R,CORE,macro,thu,up,missing,DATES,yr,N,BREAK,HERE,X)
import numpy as np
import pandas as pd
from scipy.stats import beta, ttest_1samp, t, skew, kurtosis, norm, chi2

recent=np.arange(N)>=BREAK
clean=~recent&~(thu|macro|up|CORE)
idle=recent&~CORE
key='PRODUCTION positive pre_open'
mkey='MACRO negative pre_open'
def counts():
    # Publication date for testing the generator. Use tradable_from_bar in trading tests.
    data=n.assign(day=pd.to_datetime(n.timestamp).dt.normalize(),
                  bucket=n.category+' '+n.sentiment+' '+n.window)
    c=data.groupby(['day','bucket']).size().unstack(fill_value=0)
    assert len(c)==N
    summary=pd.DataFrame({'count':c.sum(),'days':(c>0).sum(),'repeat_days':(c>1).sum(),
                          'strength':data.groupby('bucket').strength.mean()})
    for tag,b in [('all',c),('early',c.iloc[:BREAK]),('recent',c.iloc[BREAK:])]:
        summary[tag+'_mean']=b.mean()
        summary[tag+'_fano']=b.var()/b.mean()
    # The four most frequent groups within each of three named categories in the early sample.
    active=[]
    for cat in ['PRODUCTION','TRADE_POLICY','MACRO']:
        active+=list(summary[summary.index.str.startswith(cat+' ')].early_mean.nlargest(4).index)
    summary['candidate']=summary.index.isin(active)
    summary.to_csv(HERE/'generator_counts.csv')
    print(summary.loc[active,['count','repeat_days','early_fano','recent_fano']].round(3).to_string())
    print('other 42 Fano min, max',summary.loc[~summary.candidate,['all_fano','recent_fano']].agg(['min','max']))
    f=summary.recent_fano
    print('Fano outside 0.8 to 1.2',sum((abs(f-1)>.2)&summary.candidate),'of 12')
    for name in [key,mkey]:
        print(name)
        sub=data[data.bucket==name]
        for choose in [np.ones(N,dtype=bool),~recent,recent]:
            d=sub[sub.day.isin(DATES[choose])]
            hi=d[d.strength>=.60].groupby('day').size()
            print('days, articles, strong, repeats, strong repeats',sum(choose),len(d),hi.sum(),
                  sum(d.groupby('day').size()>1),sum(hi>1))
    # An implication of independent background superposition. Multiple high headlines
    # require either two background arrivals or one of each. Factorial moments use
    # the supplied parameters and were not estimated by maximizing this discrepancy.
    for cut in [.55,.60,.65]:
        rate=.067*beta.sf(cut,2.14,2.09)
        p=.18*beta.sf(cut,14.9,3.9)
        pr=1-np.exp(-rate)*(1+rate*(1-p))
        y=data[(data.bucket==key)&(data.strength>=cut)].groupby('day').size()
        print('cut, rate, p, observed repeats, expected, P(zero) under independent model',
              np.round([cut,rate,p,sum(y>=2),N*pr,(1-pr)**N],6))
    # A parameter-free sanity check from the data. Permute strengths among headlines
    # in the same bucket, preserving all observed counts.
    from math import comb
    from scipy.stats import fisher_exact
    def double_probability(a):
        count=len(a)
        strong=sum(a.strength>=.60)
        pairs=sum(a.groupby('day').size()==2)
        return 2**pairs*comb(count-2*pairs,strong-pairs)/comb(count,strong)
    print('mixed-strength pairs only, random assignment probability',double_probability(data[data.bucket==key]))
    tables=[]
    for group in [key,'PRODUCTION negative pre_open','PRODUCTION positive after_close']:
        high=data[(data.bucket==group)&(data.strength>=.6)].groupby('day').size()
        tables.append([sum(high>1),sum(high==1)])
    print('paired strong vs one',tables,'Fisher',fisher_exact([tables[0],np.sum(tables[1:],axis=0)],alternative='less'))
    corr=c[active].corr().to_numpy()
    print('largest absolute raw count correlation',np.max(np.abs(np.triu(corr,1))))

def prices():
    print('grid residual',(h[['open','close','high','low','avg_spread_usd']]*2%1).max().max())
    spr=h.avg_spread_usd.to_numpy()
    x=h.volume_lots.to_numpy()**-.5
    pred=np.rint((.18+4.90*x)*2)/2
    print('spread corr, exact, within tick',np.corrcoef(x,spr)[0,1],(pred==spr).mean(),(abs(pred-spr)<=.5).mean())
    for label,s in [('early clean',clean),('recent idle',idle),('recent signal',recent&CORE),
                    ('recent',recent),('calendar 25-26',(yr>=2025).values)]:
        result=ttest_1samp(Y[s],0)
        print(label,sum(s),'mean, t, 95% t CI',np.round([Y[s].mean(),result.statistic,*result.confidence_interval()],3))
        for part in ([s,s&CORE,s&~CORE] if label=='calendar 25-26' else [s]):
            print('sum and compounded pct',np.round([Y[part].sum()/100,100*np.expm1(np.log1p(R[part]*1e-4).sum())],3))
    sigma=R[clean].std(0,ddof=1)
    diurnal=sigma/np.sqrt(np.mean(sigma**2))
    z=R[idle]/diurnal/np.sqrt(VW[idle,None])
    print('hour profile',sigma.round(2))
    print('residual n, mean, std, skew, excess kurt, t df',z.size,z.mean(),z.std(),skew(z.ravel()),kurtosis(z.ravel()),t.fit(z.ravel())[0])
    for level in [2,3,4]:
        print('abs standardized >',level, (abs((z-z.mean())/z.std())>level).sum(),'normal expectation',z.size*2*norm.sf(level))
    print('zero returns',sum(z.ravel()==0),'out of',z.size)
    print('within-day mean correlation of 1st and 2nd half squared standardized moves',np.corrcoef((z[:,:6]**2).mean(1),(z[:,6:]**2).mean(1))[0,1])
    for a in [1,5,10,20,40]:
        lv=np.log((R**2).mean(1)**.5)
        print('log rms lag',a, np.corrcoef(lv[a:],lv[:-a])[0,1])
    # Day-level contrasts remove the unknown total mean under each profile.
    # A fit test is descriptive. The estimated reference shape has sampling error.
    profiles={'equal':np.ones(12)/12,'std':sigma/sigma.sum(),'variance':sigma**2/(sigma**2).sum()}
    frame=pd.DataFrame({'hour':np.arange(8,20),'baseline_sd':sigma,**profiles})
    for label,s in [('old Thu',~recent&thu&missing),('recent PP',recent&CORE),('recent macro',idle&macro)]:
        r=R[s]
        avg=r.mean(0)
        print(label,len(r),'total, corr(mean in trade direction,sd)',avg.sum(),np.corrcoef(np.sign(avg.sum())*avg,sigma)[0,1])
        frame[label]=avg
        for tag,w in profiles.items():
            e=(r-r.sum(1)[:,None]*w)[:,:-1]
            q=len(r)*e.mean(0)@np.linalg.solve(np.cov(e.T),e.mean(0))
            rmse=np.sqrt(np.mean((avg-w*avg.sum())**2))
            print(tag,'rmse, Wald p (approx)',np.round([rmse,chi2.sf(q,11)],5))
    frame.to_csv(HERE/'generator_hours.csv',index=False)
    x=X[~recent].astype(float)
    inter=np.array([x[:,j]*x[:,k] for j in range(1,6) for k in range(j+1,6) if (j,k)!=(1,2)]).T
    z=np.column_stack((x,inter))
    y=Y[~recent]
    inv=np.linalg.inv(z.T@z)
    b=inv@z.T@y
    meat=z*(y-z@b)[:,None]
    cov=inv@meat.T@meat@inv
    print('9 interaction coefficients, robust SE',b[6:].round(2),np.sqrt(cov.diagonal()[6:]).round(2))
    print('joint interactions robust Wald p',chi2.sf(b[6:]@np.linalg.solve(cov[6:,6:],b[6:]),9))

def liquidity():
    from sklearn.mixture import GaussianMixture
    # Daily aggregation. Use one fixed transformation for all component counts.
    daily=np.column_stack([np.log((R**2).mean(1)**.5),
                           np.log(h.volume_lots.to_numpy().reshape(N,12).sum(1)),
                           h.avg_spread_usd.to_numpy().reshape(N,12).mean(1)])
    x=(daily-daily.mean(0))/daily.std(0)
    for k in range(1,7):
        model=GaussianMixture(n_components=k,n_init=10,random_state=11).fit(x)
        forward=GaussianMixture(n_components=k,n_init=10,random_state=11).fit(x[:BREAK])
        print('components, BIC, recent log likelihood/day under early fit',k,round(model.bic(x),1),round(forward.score(x[BREAK:]),5))

if __name__=='__main__':
    counts()
    prices()
    liquidity()
