"""Stress the opening delay and the price adjustment against integer rounding changes."""
from price_tilt import *


def main():
    lp=np.log(P[::12])
    center=np.cumsum(lp)/np.arange(1,len(lp)+1)
    tilt=(-2/252*1.e4/12*(lp-center)).repeat(12)
    b=Case()
    rows=[]
    for risk in [.8,.9,1.,1.1,1.2]:
        for short in [-2.5,-3.,-3.5,-4.,-4.5]:
            t=T*np.where(G,short,13.5)
            m=np.full(L,13.5)
            ref,_=sessions(schedule(t,m,risk_multiplier=risk),b)
            for label,delta,delay in [('delay',0.,True),('price',tilt,False)]:
                alt=schedule(t+T*delta,m+(~T)*delta,delay=delay,risk_multiplier=risk)
                sim,pos=sessions(alt,b)
                diff=scores(sim)-scores(ref)
                rows.append(dict(test=label,risk=risk,short=short,base=scores(ref).mean(),
                             gain=diff.mean(),wins=sum(diff>0),worst_change=scores(sim).min()-scores(ref).min()))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'rounding.csv',index=False)
    for label,group in df.groupby('test'):
        print(label,'positive, median, range',sum(group.gain>0),group.gain.median(),group.gain.min(),group.gain.max())
        print(group.pivot(index='short',columns='risk',values='gain').round(3).to_string())


if __name__=='__main__':
    main()
