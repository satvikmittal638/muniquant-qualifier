"""Compare both baseline components and proposed additions under identical tests."""
from links import *
from backtest import history,replay,rows
from my_bot import LiveStrategy
from intraday import strong,other,news_bar
from scipy.stats import spearmanr

def sensitivity():
    results=[]
    for threshold in [.5,.55,.575,.6,.625,.65,.7]:
        x=U.iloc[:,:3].values>=threshold
        raw=x@np.array([1,1,-1])
        w=np.array([-3,0,1,2])[raw+1]*(W>=2)
        for k in [2,3,4,5]:
            for n in [2,3,4,5]:
                for cut in [.5,.75,1.]:
                    for v in [15,20,30]:
                        a=trim(np.where(x.all(1),0,w),prior(k))+mt(n,cut,v)
                        for i in [1046,1116,1226,1396]:
                            results.append(dict(start=i,threshold=threshold,filter_days=k,
                                days=n,cut=cut,vol=v,**metrics(a[i:],i)))
    pd.DataFrame(results).to_csv(OUT/'deployed_grid.csv',index=False)

def paired():
    rows=[]
    opts={'base':P,'short only':P.clip(max=0),'long only':P.clip(min=0),'symmetric':np.sign(P)*abs(S.values),
          'two lots':P.clip(-2),'clean':clean,'A':A,'C':C,'C keep triples':trim(P,prior(3))+M,
          'C no trim':clean+M,'base + M':P+M,'M':M}
    rng=np.random.default_rng(4113)
    for start in [1226,1116,1046,1396]:
        n=len(Y)-start
        for scheme in ['fixed','week','day']:
            # Same random indices and fees, different block start conventions.
            if scheme=='fixed':
                k=n//20
                idx=rng.integers(0,k,(10000,k))*20+(n%20)
            else:
                step=5 if scheme=='week' else 1
                idx=step*rng.integers(0,n//step,(10000,(n+19)//20))
            ix=((idx[:,:,None]+np.arange(20))%n).reshape(len(idx),-1)[:,:n]
            for name,p in opts.items():
                x=np.repeat(p[start:],12)
                x[0]=0
                op=H.open.values[12*start:];cl=H.close.values[12*start:]
                pnl=25*(x*(cl-op)-abs(np.diff(x,prepend=0))*op*.00025)
                pnl[-1]-=25*.00025*cl[-1]*abs(x[-1])
                r=(pnl/(1e6+pnl.cumsum()-pnl)).reshape(-1,12)
                mu=r.mean(1)[ix].mean(1)
                sr=mu/np.sqrt((r*r).mean(1)[ix].mean(1)-mu*mu)
                if name=='base':
                    baseline=sr
                    actual=r.mean()/r.std()
                    continue
                l,h=np.quantile(sr-baseline,[.025,.975])
                rows.append(dict(start=start,scheme=scheme,rule=name,sr=r.mean()/r.std(),
                                 delta=r.mean()/r.std()-actual,low=l,high=h,better=(sr>baseline).mean()))
    df=pd.DataFrame(rows)
    print(df.query('start==1226 and (scheme=="fixed" or rule=="C")').round(5).to_string(index=False))
    print(df.query('rule=="C" and scheme=="week"').round(5))
    df.to_csv(OUT/'deployment_pairs.csv',index=False)

def live():
    h=history()
    daily=rows('prices_daily.csv')
    records=[]; sensitivity=[]
    for i in range(1,1397,5):
        if i<21:continue
        d=LiveStrategy(daily[:i])
        z=replay(h,i,model=d)
        records.append(dict(offset=i,**z))
        if i in FOLDS:
            p,old=base_positions(i)
            x=np.where(old,p,C[i:i+170])
            assert np.isclose(metrics(x,i)['hourly_sr'],z['hourly_sharpe'])
            for lag in [0,1,2]:
                for fee in [.00025,.0005,.001]:
                    sensitivity.append(dict(offset=i,lag=lag,fee=fee,**metrics(x,i,delay=lag,cost=fee)))
    q=pd.DataFrame(records)
    q.to_csv(OUT/'deployed_windows.csv',index=False)
    df=pd.DataFrame(sensitivity)
    df.to_csv(OUT/'deployed_stress.csv',index=False)
    print(q.loc[q.offset.isin(FOLDS),['offset','return_pct','trades','hourly_sharpe','max_dd_pct']].round(4))
    print('sessions',len(q),'losses',sum(q.return_pct<0),'worst',q.return_pct.min(),'DD',q.max_dd_pct.max(),'min trades',q.trades.min())
    print(df.query('offset==1396').round(5).to_string(index=False))
    # Re-run after removing the weeks that favor the combined strategy most.
    for start in [1046,1116,1226,1396]:
        def pnl(p):
            x=np.repeat(p[start:],12)
            x[0]=0
            op=H.open.values[start*12:];cl=H.close.values[start*12:]
            g=25*(x*(cl-op)-abs(np.diff(x,prepend=0))*op*.00025)
            g[-1]-=abs(x[-1])*25*cl[-1]*.00025
            return g.reshape(-1,60)
        a=pnl(C);b=pnl(P)
        def sr(x):
            z=x.ravel()
            r=z/(1e6+z.cumsum()-z)
            return r.mean()/r.std()
        order=np.argsort((a-b).sum(1))
        print('start',start,'increment USD',round((a-b).sum()),'drop 1/3/5 best extra weeks')
        for k in (1,3,5):
            idx=np.sort(order[:-k])
            print(k,round((a[idx]-b[idx]).sum()),round(sr(a[idx])-sr(b[idx]),5))
        print('drop top five C weeks return',round(np.sort(a.sum(1))[:-5].sum()/1e4,3))

def false_switch():
    # Conditional scenario, not a forecast. Model only the duration of a
    # mistaken switch. The log-likelihood keeps updating even while active.
    rng=np.random.default_rng(2301)
    results=[]
    for prob in (.20,27/103):
        for sigma in (120,150,200):
            mu=np.where(rng.random((50000,34))<prob,336.,-84.)
            y=sigma*rng.standard_normal(mu.shape)
            active=(np.clip(mu*(y-mu/2)/150**2,-6,6).cumsum(1)>=4)
            active[:,0]=False
            hit=active.any(1)
            n=active.sum(1)
            results.append(dict(p_absent=prob,sigma=sigma,trigger_pct=100*hit.mean(),
                    active_at_end_pct=100*active[:,-1].mean(),
                    mean_weeks_when_triggered=n[hit].mean(),mean_weeks=n.mean(),
                    median_weeks_when_triggered=np.median(n[hit])))
    d=pd.DataFrame(results)
    print(d.round(4).to_string(index=False))
    d.to_csv(OUT/'switch_duration.csv',index=False)

def opening():
    x=R[:,0];y=R[:,1:7].sum(1)
    net=news_bar(other,'signed','sum')[:,0]
    use=strong[:,0]>=.65
    year=D.date.dt.year==2026
    results=[]
    samples={'all':use,'weak':~use,'early week':use&(W<2),'late week':use&(W>=2),
             'disagree':use&(net*x<0),'agree':use&(net*x>0)}
    for k in range(1,5):
        samples[f'Q{k}']=use&(D.date.dt.quarter==k)
    for key,m in samples.items():
        a=m&year
        ret=np.sign(x[a])*y[a]
        pos=np.zeros_like(R)
        pos[a,1:7]=np.sign(x[a])[:,None]
        results.append(dict(group=key,n=a.sum(),corr=np.corrcoef(x[a],y[a])[0,1],
                            rank=spearmanr(x[a],y[a]).statistic,mean=ret.mean(),win=(ret>0).mean(),
                            latest_usd=metrics(pos[-170:],1396)['net_pct']*1e4))
    df=pd.DataFrame(results)
    print(df.round(4).to_string(index=False))
    df.to_csv(OUT/'opening_quarters.csv',index=False)
    m=triple&(D.index>=1118)&(W>=2)
    print('triple set',Y[m].round(2),D.date[m].to_list())
    print('mean without worst',np.sort(Y[m])[1:].mean())
if __name__=='__main__':
    live()
    sensitivity()
    paired()
    false_switch()
    opening()
