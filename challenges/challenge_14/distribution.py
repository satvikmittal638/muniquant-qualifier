"""Check the distribution, contextual and liquidity hypotheses from the last note."""
from scipy.stats import kstest, beta, kurtosis, skew, chisquare, poisson
from sklearn.mixture import GaussianMixture
from audit import *


def counts():
    print('hour histogram',NEWS.timestamp.dt.hour.value_counts().sort_index().to_dict())
    print('minute range / chi-square p',NEWS.timestamp.dt.minute.min(),NEWS.timestamp.dt.minute.max(),
          chisquare(NEWS.timestamp.dt.minute.value_counts()).pvalue)
    print('strength',NEWS.strength.mean(), NEWS.strength.std(), NEWS.strength.autocorr(),
          kstest(NEWS.strength,beta(2.2,2.2).cdf).pvalue, beta.fit(NEWS.strength,floc=0,fscale=1))
    rows=[]
    streams=[]
    for (cat,w,s),group in N.groupby(['category','window','sentiment']):
        n=np.bincount(group.i//12,minlength=len(D))
        streams.append(n)
        for wd in range(5):
            sub=n[weekday[::12]==wd]
            repeated=int(sum(sub>=2))
            signal=(cat in ('INVENTORIES','MACRO') and w=='intraday' and s=='positive') or (
                cat=='GEOPOLITICS' and w=='after_close' and s=='positive' and wd==1)
            geo=(cat=='GEOPOLITICS') and (s=='positive' or w=='after_close')
            family='candidate' if signal else 'other_geo' if geo else 'background'
            rows.append((cat,w,s,wd,len(sub),sub.mean(),sub.var()/sub.mean(),(sub==0).sum(),
                         (sub==1).sum(),repeated,poisson.sf(1,sub.mean())*len(sub),family))
    df=pd.DataFrame(rows,columns=['category','window','sentiment','weekday','n','mean','fano','zero','one','repeat','expected_poisson_repeats','group'])
    df.to_csv(ROOT/'dispersion.csv',index=False)
    print('Dispersion',df.groupby('group').agg({'fano':['size','mean','std'],'repeat':['min','max']}).round(5))
    print('No repeats',sum(df.repeat==0),'high activity',sum((df.repeat==0)&(df['mean']>.12)))
    print('54 streams, max absolute off-diagonal correlation',abs(np.corrcoef(streams)-np.eye(54)).max())
    print('inventory rate before and after split',V[:1253*12].mean()*12,V[1253*12:].mean()*12)
    print('macro half-years',pd.Series(R[M]).groupby((year[M]-2020)*2+(H.timestamp.dt.month.values[M]>=7)).mean().round(2).to_dict())


def fit(x,y):
    b=np.linalg.lstsq(x,y,rcond=None)[0]
    residual=y-x@b
    se=np.sqrt(np.diag(np.linalg.inv(x.T@x))*(residual@residual)/(len(x)-len(b)))
    return b,b/se,1-residual.var()/y.var(),residual


def geometry():
    r=10000*np.log(C/P)
    parkinson=1e4*np.log(H.high/H.low).to_numpy()/np.sqrt(4*np.log(2))
    daily_p=np.sqrt((parkinson.reshape(-1,12)**2).mean(1))
    q=hour>8
    z=r/SD
    print('standardized log returns',kurtosis(z),'|z|>4',sum(abs(z)>4),'zeros',sum(z==0))
    print('intraday Parkinson and range ratios',(parkinson[q]**2).mean()/r[q].var(),
          (H.high-H.low)[q].mean()/abs(H.close-H.open)[q].mean())
    a=np.log(daily_p)
    print('log P volatility',skew(a),kurtosis(a),[pd.Series(a).autocorr(k) for k in (1,10,20,30)])
    print('mixture BIC',[round(GaussianMixture(k,n_init=5,random_state=14).fit(a[:,None]).bic(a[:,None]),2)
                        for k in (1,2,3)])
    # Each day starts with a prediction from completed hourly bars only.
    target=daily_p
    train=D.date.dt.year.values<2024
    test=~train
    norms=np.tile([50,42,38,36,30,31,41,43,38,37,37,42],len(D))
    for hl in [12,24,36,48,72,120,240]:
        v=pd.Series(np.r_[1,np.minimum((r/norms)**2,25)]).ewm(halflife=hl,adjust=False).mean().values[:-1:12]
        design=np.column_stack([np.ones(len(D)),np.sqrt(v)])
        b=np.linalg.lstsq(design[train],target[train],rcond=None)[0]
        pred=design@b
        results=[]
        for period in [test,*[D.date.dt.year.values==k for k in range(2024,2027)]]:
            results.append(1-np.mean((target[period]-pred[period])**2)/target[period].var())
        print('Volatility forecast, pooled late and individual years',hl,np.round(results,4))
    # Estimate an association using contemporaneous data. All forecast tests lag these quantities by one bar.
    volume=H.volume_lots.values
    counts=np.bincount(N.i,minlength=L)
    rv=pd.Series(r).rolling(24).std().shift().fillna(39).values
    levels=np.eye(12)[hour-8]
    design=np.column_stack([levels,ANY,counts>=2,abs(r),rv])
    b,t,rsq,res=fit(design[q,1:],np.log(volume[q]))
    print('log volume fit',rsq,'multiplier',np.exp(b[-4]),'estimates',b[-4:],'t',t[-4:])
    s=np.column_stack([levels,1/np.sqrt(volume),ANY,counts>=2,abs(r),rv])
    b,t,rsq,res=fit(s[q,1:],H.avg_spread_usd.values[q])
    print('spread fit',rsq,b[-5:],t[-5:])
    # Cross-period residuals use the volume regression estimated in the earlier period.
    tr=q&(year<2024)
    b=fit(design[tr,1:],np.log(volume[tr]))[0]
    lagged=shift(np.log(volume)-design[:,1:]@b)
    use=(year>=2024)&(hour!=9)
    for outcome in [abs(r),r,Y]:
        w=np.column_stack([np.delete(levels,1,axis=1),shift(rv),abs(shift(r)),lagged])
        b,t,rsq,res=fit(w[use],outcome[use])
        print('Volume prediction, coefficient / t',b[-1],t[-1])
    rel=H.volume_lots/H.volume_lots.groupby([hour,ANY]).transform(lambda s:s.expanding(5).mean())
    which=(year>=2024)&(shift(rel)>1.3)&(abs(shift(R))>70)
    print('extreme-volume continuation',which.sum(),edge(np.sign(shift(R))[which]*R[which]-5))


def context():
    am=R.reshape(-1,12)[:,:6].sum(1)
    pm=R.reshape(-1,12)[:,6:].sum(1)
    for x in [T&~G,T&G]:
        ix=x[::12]
        print('morning/afternoon',np.corrcoef(am[ix],pm[ix])[0,1],pm[ix&(am>0)].mean(),pm[ix&(am<=0)].mean())
    ix=np.flatnonzero(M)
    print('macro response',np.corrcoef(R[ix],R[ix+1])[0,1],edge(R[ix[R[ix]>0]+1]))
    selected=(year>=2024)&M&(R>0)
    print('recent same',edge(np.roll(R,-1)[selected]))
    # All ordered category pairs. A prior category within 1-6 bars must be known before the second.
    cat=N.category.unique()
    pairs=Family()
    for left in cat:
        prev=shift(pd.Series(np.isin(I,N.i[N.category==left])).rolling(6,min_periods=1).max())
        for right in cat:
            sig=prev*np.isin(I,N.i[N.category==right])
            for length in (1,3,12):
                pairs.add(f'{left} to {right} h{length}',sig*forward(Y,length))
    pairs.test('category_pairs')


if __name__=='__main__':
    counts()
    geometry()
    context()
