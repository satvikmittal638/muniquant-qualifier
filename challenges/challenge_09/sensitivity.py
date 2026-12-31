"""Perturb weights without selecting any of the resulting configurations."""
from robustness import *


def perturb():
    score=components()
    original=score['incumbent']
    alt=score['conditional']
    base,alpha=generate()
    sign=np.sign(hourly(past(D,3)))
    missed=running((n.category=="PHYSICAL_DEMAND")&(n.window=="after_close")&(n.sign<0))==0
    energy=running((n.category=="ENERGY_COSTS")&(n.window!="after_close"),-n.sign)
    demand=running(n.category=="PHYSICAL_DEMAND",n.sign*(n.strength+.5))
    supply=running(n.category=="SUPPLY_DISRUPTION",-n.sign)
    terms=np.stack([np.where(sign>0,.5*demand.clip(-3,1),0),
                    1.6*((sign<0)&missed),-.45*np.tanh(before(24,30)/120),
                    .85*np.sign(energy)*(abs(energy)>=2),.35*supply])
    rng=np.random.default_rng(90)
    out=[]
    paired=[]
    for i in range(302):
        weights=rng.uniform(.8,1.2,len(terms))
        band=rng.uniform(.65,.95)
        f=alpha*base['early_alone']+(1-alpha)*np.sum(weights[:,None]*terms,axis=0)
        if i<2:
            f=[original,alt][i]
            band=.80
        p=path(f,band)
        usd=pnl(p)[1]
        delayed=pnl(np.roll(p,1))[1]
        if i>=2:
            sparse=alpha*base['early_alone']+(1-alpha)*np.sum(weights[:-1,None]*terms[:-1],axis=0)
            q=path(sparse,band)
            reduced=pnl(q)[1]
            shifted=pnl(np.roll(q,1))[1]
            paired.append([i,*[sh(reduced[a*12:b*12])-sh(usd[a*12:b*12]) for a,b in [(LATE,N),(1200,1657),(1657,N)]],
                           sh(shifted[12*LATE:])-sh(delayed[12*LATE:])])
        out.append([i,sh(usd[12*LATE:]),sh(usd[12*1200:12*1657]),sh(usd[12*1657:]),sh(delayed[12*LATE:])])
    gaps=pd.DataFrame(paired,columns=['id','post','development','final','delayed'])
    gaps.to_csv(OUT/'supply_perturbation.csv',index=False)
    print("Paired supply removal",gaps.iloc[:,1:].median(),(gaps.iloc[:,1:]>0).mean())
    tbl=pd.DataFrame(out,columns=['id','post','development','final','shifted_positions'])
    tbl.to_csv(OUT/'perturbations.csv',index=False)
    print(tbl.iloc[:2].round(3))
    print(tbl.iloc[2:,1:].quantile([.05,.25,.5,.75,.95]).round(3))
    print("Fraction above incumbent", (tbl.iloc[2:,1:]>tbl.iloc[0,1:]).mean().round(3))
    for name,f in [('incumbent',original),('conditional',alt)]:
        for b in [.65,.8,.95]:
            for fee,delay in [(.00025,0),(.00050,1)]:
                a=rolling(f,band=b,fee=fee,delay=delay).iloc[LATE:]
                print(name,b,fee,delay,'min p10 median and last',np.round([a.S2040.min(),a.S2040.quantile(.1),a.S2040.median(),a.S2040.iloc[-1]],3))

if __name__=='__main__':
    perturb()
