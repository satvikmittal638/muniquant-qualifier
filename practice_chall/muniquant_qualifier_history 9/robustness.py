"""Concentration, calendar timing controls and paired tests. All comparisons are retrospective."""
from compare import *
from research import days,stats


def components():
    f,alpha=generate()
    active=f["incumbent"]
    e=running((n.category=="ENERGY_COSTS")&(n.window!="after_close"),-n.sign)
    # Keep only confirmed clusters, and remove the small energy centering offset in that variant.
    solo=np.where(abs(e)<2,.65*e,0)
    confirmed=active-.45*(1-alpha)*(solo-.20)
    # Require the old 120-day evidence for any energy bet, keep the other components.
    structural=f["no_energy"]
    gate=f["conditional"]
    return {"incumbent":active,"confirmed":confirmed,"no_energy":structural,"conditional":gate,
            "no_hourly":f["no_hourly"],"stable_75":f["stable_75"],"stable_only":f["stable_only"],
            "initial":f["initial"],"lag3_sign":f["lag3_sign"]}


def sh(x):
    return x.mean(axis=-1)/x.std(axis=-1,ddof=1)*np.sqrt(SESSION)


def robust(scores):
    ans=[]
    for k,f in scores.items():
        p=path(f)
        rs,dp=pnl(p)
        a=dp[LATE*12:]
        daily=a.reshape(-1,12).sum(1)
        dropped = np.sort(daily)[:-max(1,round(len(daily)*.01))].sum()
        wins=rolling(f).iloc[LATE:]
        late_delay=rolling(f,delay=1).iloc[LATE:]
        late_cost=rolling(f,fee=.0005).iloc[LATE:]
        ans.append([k,sh(dp[600*12:1200*12]),sh(dp[1200*12:1657*12]),sh(dp[1657*12:]),sh(a),wins.S2040.median(),
                    wins.S2040.quantile(.1),wins.S2040.min(),late_cost.S2040.median(),late_delay.S2040.median(),
                    daily.sum(),dropped,daily.max(),dp[LATE*12:][p[LATE*12:]>0].sum(),dp[LATE*12:][p[LATE*12:]<0].sum()])
    df=pd.DataFrame(ans,columns=['strategy','middle','development','final','post','median','p10','floor','cost2','delayed',
                                 'pnl','without_best_1pct','best_day','held_long','held_short'])
    print(df.round(2).to_string(index=False))
    df.to_csv(OUT/'robustness.csv',index=False)


def paired(scores,cap=2):
    rng=np.random.default_rng(908)
    data=np.stack([pnl(path(f,cap=cap))[1][12*LATE:].reshape(-1,12) for f in scores.values()])
    n_days=data.shape[1]
    def perf(w):
        avg=w@data.sum(axis=2).T/(12*n_days)
        sd=np.sqrt(w@(data**2).sum(axis=2).T/(12*n_days)-avg**2)
        return avg/sd*np.sqrt(SESSION)
    actual=perf(np.ones(n_days))
    diffs=actual[1:]-actual[0]
    rows=[]
    for length in [5,15,30]:
        starts=rng.integers(n_days,size=(5000,int(np.ceil(n_days/length))))
        seq=((starts[:,:,None]+np.arange(length))%n_days).reshape(5000,-1)[:,:n_days]
        w=np.zeros((len(seq),n_days))
        np.add.at(w,(np.arange(len(seq))[:,None],seq),1)
        a=perf(w)
        dr=a[:,1:]-a[:,0:1]
        sd=dr.std(axis=0)
        null_max=((dr-diffs)/sd).max(axis=1)
        for j,name in enumerate(list(scores)[1:]):
            rows.append([name,length,diffs[j],*np.quantile(dr[:,j],[.025,.975]),
                         (1+(null_max>=diffs[j]/sd[j]).sum())/(len(null_max)+1)])
    res=pd.DataFrame(rows,columns=['strategy','block','delta','lower','upper','max_t_p'])
    res.to_csv(OUT/'challengers.csv',index=False)
    print(res.query('block==15').round(3).to_string(index=False))


def controls(scores):
    # Preserve the order of headlines relative to one another, rotate their trading
    # day alignment. Keep actual lagged prices, costs and session boundaries.
    pn=running((n.category=="PHYSICAL_DEMAND")&(n.window=="after_close")&(n.sign<0))[::12]==0
    lag=past(D,3)
    for first,end in [(600,1200),(1200,N),(LATE,N)]:
        absent=pn[first:end]
        l=lag[first:end]
        gross=(cl[11::12]-op[::12])[first:end]*LOT
        q=op[::12][first:end]*LOT*FEE
        vals=[]
        for j in range(len(l)):
            pos=np.where(l>0,-1.,np.where((l<0)&np.roll(absent,j),2.,0.))
            val=pos*gross-abs(np.diff(pos,prepend=0))*q
            val[-1]-=abs(pos[-1])*cl[end*12-1]*LOT*FEE
            vals.append(val.sum())
        print("Daily filter news-shift diagnostic",first,end,"pnl",round(vals[0]),"rotated median",round(np.median(vals[1:])),
              "fraction >= observed",round(np.mean(np.array(vals)>=vals[0]),4))
    # P&L against a constant exposure chosen to match the realized average holding.
    p=path(scores['conditional'])[12*LATE:]
    x=price[12*LATE:]
    dp=pnl(p,x)[1]
    directional=p.mean()*(x[-1]-x[0])*LOT
    print("Post mean position",p.mean().round(3),"constant exposure USD",round(directional),"live rule USD",round(dp.sum()))
    # Recompute each post-change session with the first *entire day* missed, costs doubled, plus one-bar latency.
    f=scores["conditional"]
    results=[]
    for i in range(LATE,N-169):
        start=i*12
        # Start from zero on day two. Queue targets for one bar with the
        # same turnover rule as rolling(...,delay=1).
        u=np.clip(f[start:start+SESSION],-2,2)
        a=np.zeros(SESSION)
        pos=pending=0
        for t in range(12,SESSION):
            want=round(u[t]) if abs(u[t]-pos)>=.8 else pos
            pos,pending=pending,want
            a[t]=pos
        rs,dp=pnl(a,price[start:start+SESSION+1],.0005)
        results.append([days.iloc[i],sh(rs),dp.sum()/CAPITAL])
    frame=pd.DataFrame(results,columns=["start","S2040","net"])
    print("Joint stress",frame.net.min(),frame.S2040.min(),frame.S2040.median(),np.mean(frame.net>0))
    frame.to_csv(OUT/'joint_stress.csv',index=False)


if __name__=='__main__':
    scores=components()
    robust(scores)
    paired(scores)
    controls(scores)
