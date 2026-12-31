"""Alternative ways of expressing forecast magnitude and pricing an unknown future macro event."""
from audit import *
from variants import Case,policy,run,STARTS,BARS,variances,MULT
from plateau import sessions,scores,boot
from strategy import HOUR_SD,RISK,FEE_BP


def schedule(base,macro,probability=0.,delay=False,risk_multiplier=1.):
    # Two states. If macro news has already occurred, no future macro is expected today.
    # The optional probability is conditional on no announcement up to the previous bar.
    lots=np.arange(-5,6)
    fee=abs(lots[:,None]-lots[None,:])
    cost=np.where(fee<=5,FEE_BP*fee,1e8)+1.e-11*fee+1.e-13*abs(lots)[None,:]
    scale=variances(Case())*P[::12]/3000*RISK*risk_multiplier
    done=np.broadcast_to(-FEE_BP*abs(lots),(len(D),11))
    waiting=done
    out=np.zeros((len(D),12,11),dtype=int)
    pulse=M.reshape(-1,12)
    past=pulse.cumsum(1)>0
    for j in reversed(range(12)):
        mu=base[j::12].copy()
        if delay and j==0:
            mu[mu<0]=0
        def bellman(forecast,future):
            state=forecast[:,None]*lots-(scale*(HOUR_SD[j]**2+forecast**2))[:,None]*lots**2+future
            values=state[:,None,:]-cost
            return values.max(2),values.argmax(2)-5
        ordinary,choice=bellman(mu,done)
        burst,now=bellman(mu+macro[j::12],done)
        pending,wait=bellman(mu,waiting)
        out[:,j]=np.where(pulse[:,j,None],now,np.where(past[:,j,None],choice,wait))
        out[(~T[::12])&(~pulse[:,j]),j]=0
        p=probability if j else 0.
        waiting=(1-p)*pending+p*burst
        done=ordinary
    return out.reshape(-1,11)


def fit_model(kind):
    # Predictions for every year from 2022 are frozen at the start of the year.
    # Fit all three conditional means together by weighted least squares.
    price=np.repeat(P[::12],12)
    vol=np.sqrt(np.repeat(variances(Case()),12))
    usual=np.tile(HOUR_SD,len(D))
    size={'bp':np.ones(L),'dollars':3000/price,'price':price/3000,
          'daily vol':vol,'hour vol':usual/39,'total vol':vol*usual/39,
          'inverse vol':1/vol}[kind]
    X=np.stack([T&~G,T&G,M],axis=1)*size[:,None]
    base=np.zeros(L)
    macro=np.zeros(L)
    for yr in range(2022,2027):
        test=year==yr
        train=year<yr
        weight=1/(vol*usual)
        b=np.linalg.lstsq(X[train]*weight[train,None],R[train]*weight[train],rcond=None)[0]
        base[test]=X[test,:2]@b[:2]
        macro[test]=size[test]*b[2]
    return base,macro


def main():
    base=T*np.where(G,-3.5,13.5)
    macro=np.full(L,13.5)
    standard=schedule(base,macro)
    assert np.array_equal(standard,policy(Case()))
    assert np.array_equal(schedule(base,macro,delay=True),policy(Case(delay=True)))
    use=year>=2022
    active=use&(T|M)
    rows=[]
    def assess(tag,a,b,pol):
        f=a+b*M
        result=[]
        for yr in range(2022,2027):
            ix=np.flatnonzero(year==yr)
            r=run(pol,Case(),ix[0],ix[-1]+1)
            result.append(r['sr170'])
        rows.append(dict(name=tag,active_mse=((R[active]-f[active])**2).mean(),
                         mean=np.mean(result),**{str(2022+j):v for j,v in enumerate(result)}))
    assess('deployed',base,macro,standard)
    ref,positions=sessions(standard,Case())
    for p in [0.02,.04,.06]:
        alt=schedule(base,macro,p)
        r,q=sessions(alt,Case())
        print('future macro chance, targets changed, mean and CI',p,(q!=positions).sum(),scores(r).mean(),
              np.quantile(boot(r)-boot(ref),[.025,.975]))
        assess('future '+str(p),base,macro,alt)
    for name in ['bp','dollars','price','daily vol','hour vol','total vol','inverse vol']:
        a,b=fit_model(name)
        assess('prior '+name,a,b,schedule(a,b))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'forecast_models.csv',index=False)
    print(df.round(4).to_string(index=False))


if __name__=='__main__':
    main()
