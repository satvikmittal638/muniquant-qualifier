"""Limit the slow price forecast to dates with a current news position opportunity."""
from forecast_models import *
from variants import ou


def fit():
    x=np.log(D.close).shift().to_numpy()
    change=1e4*np.log(D.close/D.open).to_numpy()
    means=pd.Series(x).rolling(250).mean().to_numpy()
    prior=np.zeros(len(x))
    rolling=np.zeros(len(x))
    for i in range(252,len(x)):
        # Today's opening level equals yesterday's close. Targets end yesterday.
        xx=x[1:i]
        b,a=np.polyfit(xx,change[1:i],1)
        prior[i]=(a+b*x[i])/12
        rolling[i]=min(0,b)*(x[i]-means[i])/12
    # Prevent short training histories from overwhelming the two main forecasts.
    return prior.clip(-3,3).repeat(12),rolling.clip(-3,3).repeat(12)


def policy_with_tilt(extra):
    # Add once on active bars. On Tuesdays macro is additive to a price-adjusted forecast.
    return schedule(T*(np.where(G,-3.5,13.5)+extra),13.5+extra*(~T))


def main():
    level,rolling=fit()
    b=Case()
    ref,pos=sessions(policy(b),b)
    for label,tilt in [('prior linear',level),('rolling',rolling),('threshold',ou().astype(float)),
                       ('level3100',(-2/252*1e4/12*np.log(P[::12]/3100)).repeat(12))]:
        pol=policy_with_tilt(tilt)
        r,q=sessions(pol,b)
        delta=scores(r)-scores(ref)
        print(label,'mean,wins,paired interval,changed,annual changes',
              np.round([scores(r).mean(),sum(delta>1e-10),*np.quantile(boot(r)-boot(ref),[.025,.975]),
                        (q!=pos).sum()],4))
        years=[]
        for test in range(2022,2027):
            idx=np.flatnonzero(year==test)
            years.append(run(pol,b,idx[0],idx[-1]+1)['sr170']-run(policy(b),b,idx[0],idx[-1]+1)['sr170'])
        print(np.round(years,3))
    # Conditional measurement before deciding whether tilt should target news hours at all.
    for tag,flag in [('news',T|M),('other',~T&~M)]:
        for group in [year>=2022,year>=2024]:
            ix=flag&group
            contribution=ix*level*Y
            print(tag,ix.sum(),'residual correlation and week statistic',
                  np.corrcoef(Y[ix],level[ix])[0,1],stat(by_week(contribution)))

if __name__=='__main__':
    main()
