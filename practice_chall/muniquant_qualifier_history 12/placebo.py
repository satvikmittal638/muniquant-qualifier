"""Preserve the calendar, change when news arrives, and refit each placebo."""
from robustness import (np,pd,ROOT,op,cl,lr,N,year,dow,tu,we,supply,analyst,factor,
                        risk,variants,recent)
from scipy.signal import lfilter

LOOKBACK=250
DECAY=.5**(1/120)
DAYS=np.arange(N)
SPLITS=[year>=2020,year>=2024,recent,year==2026]


def past_sum(v):
    z=lfilter([1],[1,-DECAY],v,axis=1)
    z[:,LOOKBACK:] -= DECAY**LOOKBACK*z[:,:-LOOKBACK]
    return np.column_stack([np.zeros(len(v)),z[:,:-1]])


def paths(idx,mode):
    def shifted(array,which):
        if mode in ('all',which):
            return array[idx]
        return np.broadcast_to(array,idx.shape)
    x=shifted(factor,'production')
    s=shifted(supply,'supply')
    a=shifted(analyst,'analyst')
    tuesday=tu*np.where(s,30,-120)
    residual=lr.sum(axis=1)-tuesday-we*np.where(a==20,100,-25)
    beta=np.clip(past_sum(x*residual)/(past_sum(x*x)+3),-90,90)
    beta[:,:60]=0
    prod=x*beta
    normal=prod+tuesday
    scale=23*np.clip(.35+.65*risk,.65,1.5)
    lots=np.rint(np.sign(normal)*np.maximum(abs(normal)-5,0)/scale)
    goal=np.repeat(lots[:,:,None],12,axis=2)
    for hh in range(8,20):
        left=np.maximum(1,20-a[:,we])
        daily=prod[:,we]
        edge=daily-240/left-40*(hh==19)
        quiet=.2/(.2+.8*(19-hh)/11)
        before=np.maximum(daily+min(60,100*quiet)-10,0)*(hh>=9)
        goal[:,we,hh-8]=np.where(a[:,we]<=hh,np.rint(edge/scale[we]),
                                  np.minimum(2,np.rint(before/scale[we])))
    pos=np.clip(goal.reshape(len(idx),-1),-5,5)
    # A reversal needs at most two eligible opens. Fix any second-order clips as well.
    while True:
        rows,j=np.where(np.abs(np.diff(pos,axis=1))>5)
        if not len(rows):
            break
        # Adjacent reversals depend on the previous realized fill. Process
        # only the first in each consecutive group before recomputing.
        first=np.r_[True,(np.diff(rows)!=0)|(np.diff(j)!=1)]
        rows,j=rows[first],j[first]
        pos[rows,j+1]=pos[rows,j]+np.clip(pos[rows,j+1]-pos[rows,j],-5,5)
    return pos


def measure(pos):
    out=[]
    for m in SPLITS:
        i=np.flatnonzero(m)
        x=pos[:,12*i[0]:12*(i[-1]+1)]
        opening=op[m].ravel()
        closing=cl[m].ravel()
        pnl=25*(x*(closing-opening)-np.abs(np.diff(x,axis=1,prepend=0))*opening*.00025)
        pnl[:,-1]-=25*closing[-1]*.00025*abs(x[:,-1])
        rets=pnl/(1e6+np.cumsum(pnl,axis=1)-pnl)
        out.append(rets.mean(axis=1)/rets.std(axis=1,ddof=1))
    return np.stack(out,axis=1)


def main(reps=1999):
    aligned=paths(DAYS[None,:],'all')
    assert np.array_equal(aligned[0],variants()['Selected'].ravel())
    obs=measure(aligned)[0]
    rng=np.random.default_rng(12)
    # Common rotation for all weekdays in each year. Preserve same-day tag
    # structure in the joint placebo, and preserve the original prices throughout.
    idx=np.tile(DAYS,(reps,1))
    for y in range(2020,2027):
        shift=rng.integers(0,52,size=(reps,1))
        for weekday in range(5):
            sub=DAYS[(year==y)&(dow==weekday)]
            idx[:,sub]=sub[(np.arange(len(sub))+shift)%len(sub)]
    print('From 2020, 2024, 2025 and 2026 through the end, respectively')
    print('Aligned',obs.round(5))
    summary=[]
    for mode in ['all','supply','analyst','production']:
        placebo=np.vstack([measure(paths(idx[i:i+24],mode)) for i in range(0,reps,24)])
        p=(1+(placebo>=obs).sum(axis=0))/(1+reps)
        print(mode,'median',np.round(np.median(placebo,axis=0),5),'upper 95th',
              np.quantile(placebo,.95,axis=0).round(5),'p',p)
        for j,yr in enumerate([2020,2024,2025,2026]):
            summary.append((mode,yr,obs[j],np.median(placebo[:,j]),np.quantile(placebo[:,j],.95),p[j]))
    pd.DataFrame(summary,columns=['shift','start','actual','median','q95','tail']).to_csv(
        ROOT/'placebo.csv',index=False,float_format='%.6f')


if __name__=='__main__':
    main()
