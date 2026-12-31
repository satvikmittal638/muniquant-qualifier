"""Sensitivity of opening risk to pooling the 12 hour effects, with event-level errors."""
from forecast_models import *
from variants import START


def main():
    # Conditional on a short day. Daily block is the observation.
    sample=(T&G)[::12]
    x=(R-M*13.5).reshape(-1,12)[sample]
    dif=x[:,0]-x[:,1:].mean(1)
    se=dif.std(ddof=1)/np.sqrt(len(dif))
    estimate=dif.mean()
    within=(x.var(0,ddof=1)/len(dif)).mean()
    hetero=max(0,x.mean(0).var(ddof=1)-within)
    print('open, other mean, sample difference, se',x[:,0].mean(),x[:,1:].mean(),estimate,se)
    print('cross-hour dispersion less expected noise, bp2',hetero)
    for scale in [0.,1.,2.,3.5,5.,10.]:
        w=scale**2/(scale**2+se**2)
        adjusted=-3.5+w*estimate
        print('prior sd, weight, implied opening drift',scale,round(w,4),round(adjusted,3))
    # If the true short drift were shared between hours, would the opening loss be unusual?
    b=Case()
    ref,q=sessions(policy(b),b)
    delay,new=sessions(policy(Case(delay=True)),b)
    idx=STARTS[:,None]+np.arange(BARS)
    flag=(T&G&(hour==8))[idx]
    assert (q[~flag]==new[~flag]).all() and not new[flag].any()
    # For each session keep all other bar P&L, transaction costs and actual position sizes.
    # Regenerate first-hour outcomes from mean plus randomly signed empirical innovations.
    # Freeze dollar denominators for a local approximation.
    prev=START*np.cumprod(np.column_stack([np.ones(len(q)),1+ref[:,:-1]]),axis=1)
    expo=25*q*P[idx]/prev/1e4
    rng=np.random.default_rng(414)
    delta=[]
    for j in range(len(ref)):
        m=flag[j]
        actual=R[idx[j,m]]
        signs=rng.choice([-1.,1.],(5000,len(actual)))
        typical=(actual-actual.mean())*signs
        rest=ref[j,~m]
        old=ref[j,m]
        coeff=expo[j,m]
        seq=[]
        for drift in (0,-1.75,-3.5,-5.25,-7):
            value=old+coeff*(typical+drift-actual)
            mean=(value.sum(1)+rest.sum())/BARS
            ms=((value**2).sum(1)+(rest**2).sum())/BARS
            seq.append(scores(delay)[j]-MULT*mean/np.sqrt(ms-mean**2))
        delta.append(seq)
    d=np.mean(delta,axis=0)
    print('mean waiting gain when only opening bars resampled, p waiting wins')
    for row in d:
        print(round(row.mean(),4),round((row>0).mean(),3),np.round(np.quantile(row,[.025,.975]),3))

if __name__=='__main__':
    main()
