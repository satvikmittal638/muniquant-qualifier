"""Does the candidate survive nearby risk settings, execution stress and time splits?"""
from price_tilt import *
from execution import replay
from deployment import candidates


def check():
    lp=np.log(P[::12])
    center=np.cumsum(lp)/np.arange(1,len(lp)+1)
    tilt=(-2/252*1.e4/12*(lp-center)).repeat(12)
    b=Case()
    t=T*np.where(G,-3.5,13.5)
    m=np.full(L,13.5)
    base=policy(b)
    adjusted=policy_with_tilt(tilt)
    ref,q=sessions(base,b)
    alt,new=sessions(adjusted,b)
    idx=STARTS[:,None]+np.arange(BARS)
    print('changed bars',sum((q!=new).ravel()))
    for mask in [T&~G,T&G,~T&M]:
        flag=mask[idx]
        print('n, changed bars, raw change in cumulative equity bp, tilt vs residual r',
              flag.sum(),sum(q[flag]!=new[flag]),1.e4*(alt-ref)[flag].sum(),
              np.corrcoef(tilt[idx][flag],Y[idx][flag])[0,1])
    for yr in range(2020,2027):
        flag=year[idx]==yr
        pooled=lambda a:MULT*a.mean()/a.std()
        print('year, gain, gain without year',yr,
              round(pooled(alt[flag])-pooled(ref[flag]),4),
              round(pooled(alt[~flag])-pooled(ref[~flag]),4))
    # Fix total dollars of risk to several nearby settings. Do not optimize by choosing the best.
    for delay in [False,True]:
        for risk in (.8,.9,1.,1.1,1.2):
            a=schedule(t,m,delay=delay,risk_multiplier=risk)
            z=schedule(t+T*tilt,m+(~T)*tilt,delay=delay,risk_multiplier=risk)
            r,_=sessions(a,b)
            s,_=sessions(z,b)
            gain=scores(s)-scores(r)
            print('delay, risk, mean change, wins',delay,risk,round(gain.mean(),4),sum(gain>0))
    events=np.random.default_rng(31414).random((100,BARS,len(STARTS)))
    for prob in [0,.05,.15]:
        for fee in (0.,1.):
            diff=replay(adjusted,events<prob,True,fee)-replay(base,events<prob,True,fee)
            print('late probability, extra fee, mean change, wins',prob,fee,diff.mean(),sum(diff.mean(0)>0))
    # Only use early sessions to select a risk multiplier and speed. Compare with the same
    # news model without a tilt under that risk setting. Score on the next session.
    rows=[]
    for risk in [.8,.9,1.,1.1,1.2]:
        for speed in [0,1,2,3]:
            a=tilt*speed/2
            pol=schedule(t+T*a,m+(~T)*a,risk_multiplier=risk)
            r,_=sessions(pol,b)
            rows.append(scores(r))
    perf=np.stack(rows).reshape(5,4,10)
    diffs=[]
    for j in range(3,10):
        old=perf[:,:,:j].mean(2)
        best=np.unravel_index(old.argmax(),old.shape)
        plain=np.argmax(old[:,0])
        diffs.append(perf[best][j]-perf[plain,0,j])
        print(j+1,'selected risk index, speed, vs re-estimated no tilt',best,round(diffs[-1],4))
    print('paired mean',np.mean(diffs))


if __name__=='__main__':
    check()
