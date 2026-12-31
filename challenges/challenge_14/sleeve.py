"""A separate virtual news position prevents the price trade feeding back into the news optimizer."""
from plateau import *


def isolated(case,news,extra,record=False):
    # All 321 variants at once, ten flat starts. Each target formed from the independent positions.
    pos=np.zeros((len(extra),10),int)
    nav=np.full(pos.shape,float(START))
    first=np.zeros_like(nav)
    second=np.zeros_like(nav)
    series=[]
    for k in range(BARS):
        i=STARTS+k
        target=news[:,k]+extra[:,i] if k else np.zeros_like(pos)
        limit=np.minimum(case.cap,(.999*nav/(TONNES*P[i]*1.00025)).astype(int))
        new=pos+np.clip(np.clip(target,-limit,limit)-pos,-case.clips*5,case.clips*5)
        pnl=TONNES*((C[i]-P[i])*new-FEE_BP*.0001*P[i]*abs(new-pos))
        if k==BARS-1:
            pnl-=TONNES*C[i]*FEE_BP*.0001*abs(new)
        if record:
            series.append(pnl/nav)
        first+=pnl/nav
        second+=(pnl/nav)**2
        nav+=pnl
        pos=new
    if record:
        return np.stack(series,axis=-1)
    return MULT*first/np.sqrt(BARS*second-first**2)


def main():
    days=np.arange(180,501)
    extras=np.stack([ou(k) for k in days])
    summary=pd.DataFrame({'days':days})
    for case in (Case(),Case(10,True,36,False,2)):
        base,news=sessions(policy(case),case)
        assert np.allclose(isolated(case,news,extras[:1]*0),scores(base))
        s=isolated(case,news,extras)
        gain=s.mean(1)-scores(base).mean()
        print(case.cap,'n improved in 200-500, min/max, 250 mean/worst, wins vs base',
              sum(gain[20:]>0),gain[20:].min(),gain[20:].max(),s[70].mean(),s[70].min(),
              sum(s[70]>scores(base)))
        selected=[200,250,300,400,500]
        returns=isolated(case,news,extras[np.array(selected)-180],record=True)
        ref=boot(base)
        for k,r in zip(selected,returns):
            x=scores(r)
            assert np.allclose(x,s[k-180])
            print(k,'mean, worst, last, wins, paired interval',np.round([x.mean(),x.min(),x[-1],
                 sum(x>scores(base)),*np.quantile(boot(r)-ref,[.025,.975])],4))
        summary[f'cap{case.cap}_gain']=gain
    live=sessions(policy(Case()),Case())[0]
    for clips in (1,2):
        case=Case(10,True,36,False,clips)
        news=sessions(policy(case),case)[1]
        r=isolated(case,news,ou(250)[None,:],record=True)[0]
        print('cap10 delay OU250 vs current, clips, mean, wins, paired interval',clips,scores(r).mean(),
              sum(scores(r)>scores(live)),np.quantile(boot(r)-boot(live),[.025,.975]))
    summary.to_csv(ROOT/'isolated.csv',index=False)

if __name__=='__main__':
    main()
