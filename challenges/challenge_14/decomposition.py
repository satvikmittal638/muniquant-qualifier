"""Separate risk arithmetic from feasible netting. Test changes in background drift."""
from audit import *
from plateau import scores,sessions,boot
from variants import Case,policy,STARTS,BARS,MULT,ou
from sleeve import isolated


def price_components():
    logr=1.e4*np.log(C/P)
    lp=np.log(P)
    inv=np.maximum.reduce([shift(V.astype(int),k) for k in range(3)])>0
    clean=~T&~M&~inv
    for era in [day<1253,day>=1253]:
        x=lp[clean&era]
        y=logr[clean&era]
        slope,intercept=np.polyfit(x,y,1)
        print('clean n, mean, naive t, weekly stat, equilibrium, slope',len(y),*edge(y),
              stat(by_week(logr*(clean&era))),np.exp(-intercept/slope),slope)
        for inv_bp in [-14.,-12.]:
            models=[T*np.where(G,-3.5,13.5),M*13.5,inv*(day<1253)*inv_bp]
            remaining=logr-sum(models)
            print('inventory bp, total, Tue, macro, Inv, residual log %, residual mean and weekly stat',
                  inv_bp,np.round([a[era].sum()/100 for a in [logr,*models,remaining]]+
                                    [remaining[era].mean(),stat(by_week(remaining*era))],4))
    # Nested price regression with intercept and lagged log level, no lookahead.
    close=np.log(D.close)
    level=close.shift()
    dev=level-level.rolling(250).mean()
    daily=close.diff()*1e4
    years=D.date.dt.year.values
    for mask in [years>=2021,(years>=2021)&(years<=2023),years>=2024]:
        x=np.column_stack([np.ones(len(D)),level,dev])[mask]
        y=daily.values[mask]
        b=np.linalg.lstsq(x,y,rcond=None)[0]
        se=np.sqrt(np.diag(np.linalg.inv(x.T@x))*np.sum((y-x@b)**2)/(len(y)-3))
        print('level and deviation, naive t',b[1:].round(3),(b/se)[1:].round(3))
    # Forecast skills on four future calendar years fitted on available history only.
    for target in [daily.values, (logr-BASE).reshape(-1,12).sum(1)]:
        predictions=[]
        for test_year in range(2022,2027):
            train=(years>=2021)&(years<test_year)
            test=years==test_year
            estimates=[]
            for cols in [[level],[dev],[level,dev]]:
                design=np.column_stack([np.ones(len(D)),*cols])
                fit=np.linalg.lstsq(design[train],target[train],rcond=None)[0]
                estimates.append(design[test]@fit)
            predictions.append(np.column_stack([target[test],*estimates]))
        for batch in [*predictions,np.vstack(predictions)]:
            print('n, forecast R2 level / dev / both',len(batch),
                  np.round(1-((batch[:,[0]]-batch[:,1:])**2).sum(0)/(batch[:,0]@batch[:,0]),6))
    # Estimate a clean-bar shift conditional on price. Split at last inventory-effect day.
    post=(day>=1253).astype(float)
    centered=lp-np.log(3100)
    design=np.stack([np.ones(L),centered,post,post*centered],axis=1)
    x=design[clean]
    y=logr[clean]
    beta=np.linalg.lstsq(x,y,rcond=None)[0]
    # Week-cluster sandwich SE with all regressors jointly estimated.
    contributions=x*(y-x@beta)[:,None]
    weekly=np.stack([np.bincount(WK[clean],weights=v) for v in contributions.T],axis=1)
    inv_x=np.linalg.inv(x.T@x)
    se=np.sqrt(np.diag(inv_x@weekly.T@weekly@inv_x))
    print('background conditional shift, coefficients, weekly t',beta.round(4),(beta/se).round(4))


def ratios(a,b):
    sa=a.mean()/a.std()
    sb=b.mean()/b.std()
    rho=np.corrcoef(a.ravel(),b.ravel())[0,1]
    r=b.std()/a.std()
    optimal=(sb-rho*sa)/(sa-rho*sb)
    predicted=(sa+r*sb)/np.sqrt(1+r*r+2*r*rho)
    assert np.isclose(predicted,(a+b).mean()/(a+b).std())
    return np.array([1e4*a.std(),1e4*b.std(),sa,sb,rho,r,optimal,optimal/r,
                     sa*MULT,predicted*MULT,100*r*r/(1+2*r*rho+r*r)])


def risk():
    zero=np.zeros((10,BARS),dtype=int)
    signal=ou(250)
    pure=isolated(Case(),zero,signal[None,:],record=True)[0]
    for case in [Case(),Case(10,True,36,False,2),Case(13,True,36,True,2)]:
        pol=policy(case)
        a,news=sessions(pol,case)
        combo=isolated(case,news,signal[None,:],record=True)[0]
        print('cap',case.cap,'sigma A/B, SA, SB, corr, r, optimal, lots, SrA, linear sum, variance share',
              ratios(a,pure).round(5))
        print('net execution pooled, mean',combo.mean()/combo.std()*MULT,scores(combo).mean())
        opt=[ratios(x,y)[7] for x,y in zip(a,pure)]
        print('window-specific implied lots',np.round(opt,2))
        if case.cap==5:
            for cut in (1.5,1.75,2.,2.25):
                sim=isolated(case,news,ou(250,cut)[None,:],record=True)[0]
                print('threshold, mean, wins, paired CI',cut,scores(sim).mean(),
                      sum(scores(sim)>scores(a)+1e-10),np.quantile(boot(sim)-boot(a),[.025,.975]))


if __name__=='__main__':
    price_components()
    risk()
