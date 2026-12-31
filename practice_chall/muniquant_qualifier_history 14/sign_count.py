"""Follow-up to the strongest sign-count association with longer blocks and prior price controls."""
from stream_metrics import *
from variants import ou
from validation import path

def multiple():
    for n in (4,13):
        rng=np.random.default_rng(14007)
        scores=[]
        keep=[]
        for name,x in streams():
            z=((x-x.mean())/x.std()).fillna(0).values
            for k in (1,6,12,60):
                y=forward(Y,k)
                mask=x.notna().to_numpy()&(I+k<=L)
                contribution=z*mask*(y-y[mask].mean())
                w=np.bincount(WK//n,weights=contribution)
                scores.append(w/np.linalg.norm(w))
                keep.append(name=='signs3000' and k==60)
        score=np.stack(scores)
        obs=abs(score.sum(1))
        ref=np.max(abs(rng.choice([-1.,1.],(9999,score.shape[1]))@score.T),axis=1)
        print('block weeks, sign t, p, family min p',n,obs[keep],(1+sum(ref>=obs[keep]))/10000,
              (1+sum(ref>=obs.max()))/10000)

def compare():
    counts=pd.Series(np.sign(R)).rolling(3000).sum().shift().to_numpy()/np.sqrt(3000)
    count=counts[::12]
    lp=pd.Series(np.log(D.close))
    z=((lp-lp.rolling(250).mean())/lp.rolling(250).std()).shift().to_numpy()
    ret=lp.diff(250).shift().to_numpy()
    f=Y.reshape(-1,12).sum(1)
    print('r count with z and trailing return',np.corrcoef(np.stack([count,z,ret])[:,251:])[0])
    x=np.stack([np.ones(len(D)),z,ret],axis=1)
    yr=D.date.dt.year.to_numpy()
    train=(yr<2024)&(np.arange(len(D))>250)
    test=yr>=2024
    fitted=x@np.linalg.lstsq(x[train],count[train],rcond=None)[0]
    for label,c in [('raw',count),('increment',count-fitted)]:
        for subset in (train,test):
            v=c[subset]-c[subset].mean()
            response=f[subset]-f[subset].mean()
            contrib=v*response
            print(label,'n r block20 stat',len(v),np.corrcoef(v,response)[0,1],
                  stat(np.bincount(np.arange(len(v))//20,weights=contrib)))
    b=Case()
    table=policy(b)
    baseline,_=sessions(table,b)
    for cut in [0.,1.,1.5]:
        pos=-np.sign(np.nan_to_num(count))*(abs(count)>cut)
        extra=np.repeat(pos,12).astype(int)
        single=path(extra,0,L)
        result,_=sessions(table,b,extra)
        print('threshold, standalone % and n, combined mean, wins, paired change',cut,
               single['ret'],single['trades'],scores(result).mean(),sum(scores(result)>scores(baseline)),
               np.quantile(boot(result)-boot(baseline),[.025,.975]))

if __name__=='__main__':
    multiple()
    compare()
