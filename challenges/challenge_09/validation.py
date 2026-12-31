"""Challenge 9 post-selection checks, with no parameter selection. See SOLUTION.md for limits."""
from compare import *
from research import stats, bh

def regression(y, x, bandwidth=10):
    # Newey-West using daily score vectors. Estimates here are descriptive.
    inv=np.linalg.pinv(x.T@x)
    coef=inv@x.T@y
    g=x*(y-x@coef)[:,None]
    meat=g.T@g
    for k in range(1,bandwidth+1):
        cross=g[k:].T@g[:-k]
        meat+=(1-k/(bandwidth+1))*(cross+cross.T)
    return coef, np.sqrt((inv@meat@inv).diagonal().clip(min=0))


def measure_interaction():
    lag=past(D,3)
    down=(lag<0).astype(float)
    absent=(running((n.category=='PHYSICAL_DEMAND')&(n.window=='after_close')&(n.sign<0))[::12]==0).astype(float)
    records=[]
    # Use daily log returns. Verify if "missing headline" is still predictive
    # after conditioning on prices and broad, changing market direction.
    # No forecasts use these period dummies.
    for era,i,j in [('first',12,600),('middle',600,1200),('recent',1200,N),('all',12,N)]:
        ii=np.arange(i,j)
        blocks=np.eye(1+(j-i-1)//60)[(ii-i)//60]
        x=np.column_stack([down,absent,down*absent,lag==0,past(D,1)/100,past(D,2)/100,lag/100,
                           past(D,4)/100,past(D,8)/100,past(D,12)/100])[ii]
        for kind,design in [('additive',np.delete(x,2,axis=1)),('interaction',x)]:
            beta,se=regression(D[ii],np.column_stack([design,blocks]))
            for k,name in enumerate(['down','absent']+(['interaction'] if kind=='interaction' else [])):
                records.append([era,kind,name,beta[k],se[k],beta[k]-1.96*se[k],beta[k]+1.96*se[k]])
    frame=pd.DataFrame(records,columns=['period','spec','term','coef','se','lo','hi'])
    frame.to_csv(OUT/'interaction.csv',index=False)
    print(frame.round(2).to_string(index=False))
    # Control for searching all 36 possible pre-open / previous evening absence flags.
    out=[]
    for tags,items in n.loc[n.window!='intraday'].groupby(['category','window','sentiment']):
        ids=ix[items.index]
        missing=(np.bincount(ids[ids>=0]//12,minlength=N)==0).astype(float)
        vals=[]
        for i,j in [(12,600),(600,1200),(1200,N),(12,N)]:
            ii=np.arange(i,j)
            blocks=np.eye(1+(j-i-1)//60)[(ii-i)//60]
            co,err=regression(D[ii],np.column_stack([missing[ii],down[ii],(lag[ii]==0),lag[ii]/100,blocks]))
            vals.extend([co[0],co[0]/err[0]])
        out.append([*tags,*vals])
    frame=pd.DataFrame(out,columns=['category','window','side','early','t1','middle','t2','recent','t3','all','t'])
    frame['p36']=(36*2*stats.norm.sf(abs(frame.t))).clip(0,1)
    frame=frame.sort_values('t',key=abs,ascending=False)
    frame.to_csv(OUT/'absence_controls.csv',index=False)
    print(frame.head().round(3).to_string(index=False))


def decomposition():
    base,alpha=generate()
    lag=hourly(past(D,3))
    missing=running((n.category=='PHYSICAL_DEMAND')&(n.window=='after_close')&(n.sign<0))==0
    signed=running(n.category=='PHYSICAL_DEMAND',n.sign*(n.strength+.5))
    energy=running((n.category=='ENERGY_COSTS')&(n.window!='after_close'),-n.sign)
    terms={'down_absent':1.6*((lag<0)&missing),'up_demand':.5*signed.clip(-3,1)*(lag>0),
           'delayed':-.45*np.tanh(before(24,30)/120),'cluster':.85*np.sign(energy)*(abs(energy)>=2),
           'supply':.35*running(n.category=='SUPPLY_DISRUPTION',-n.sign)}
    total=sum(terms.values())
    mixes={'deployed':base['conditional'],'no_early':total}
    assert np.allclose(base['conditional'],alpha*base['early_alone']+(1-alpha)*total)
    for name,term in terms.items():
        mixes['remove_'+name]=base['conditional']-(1-alpha)*term
    mixes['constant_long_branch']=base['conditional']+(1-alpha)*(1.6*((lag<0)&~missing))
    mixes['constant_short_branch']=base['conditional']+(1-alpha)*(-(lag>0).astype(float)-terms['up_demand'])
    mixes['core_only']=alpha*base['early_alone']+(1-alpha)*(terms['down_absent']+terms['up_demand'])
    res=[]
    for name,f in mixes.items():
        a=rolling(f).iloc[LATE:]
        pre=rolling(f).iloc[127:LATE-169]
        res.append([name,pre.S2040.median(),a.S2040.median(),a.S2040.min(),a.trades.min(),*a.S2040.iloc[[-341,-171,-1]]])
    frame=pd.DataFrame(res,columns=['variant','early_median','post_median','post_min','min_trades','third_last','penultimate','last'])
    print(frame.round(2).to_string(index=False))
    frame.to_csv(OUT/'decomposition.csv',index=False)


def selection():
    # Compare the observed strategy to a null allowing selection over all
    # compare.generate() scores. Bootstrap centered 
    # daily P&L t statistics. Keep the same date weights across strategies.
    base,_=generate()
    daily=np.stack([pnl(path(f))[1][12*LATE:].reshape(-1,12).sum(1) for f in base.values()]).T
    count=len(daily)
    rng=np.random.default_rng(918)
    out=[]
    for length in [5,15,30]:
        starts=rng.integers(count,size=(5000,int(np.ceil(count/length))))
        ids=((starts[:,:,None]+np.arange(length))%count).reshape(len(starts),-1)[:,:count]
        w=np.zeros((len(ids),count))
        np.add.at(w,(np.arange(len(ids))[:,None],ids),1)
        sample=w@daily/count
        se=sample.std(axis=0)
        obs=daily.mean(axis=0)/se
        maxstat=((sample-daily.mean(axis=0))/se).max(axis=1)
        for k,name in enumerate(base):
            out.append([name,length,daily[:,k].mean(),se[k],obs[k],(1+sum(maxstat>=obs[k]))/(1+len(maxstat))])
    frame=pd.DataFrame(out,columns=['strategy','days','avg_usd','std_error','t','max_t_p'])
    print('Base family size',len(base))
    print(frame.loc[frame.strategy.isin(['conditional','incumbent','lag3_sign','energy_intraday'])].round(4).to_string(index=False))
    frame.to_csv(OUT/'selection.csv',index=False)


if __name__=='__main__':
    measure_interaction()
    decomposition()
    selection()
