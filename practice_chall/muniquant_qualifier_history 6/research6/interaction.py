"""Do published labels tell us more than price action and existing daily inputs?
Approximate family-wise null via common 3-week wild score signs.
"""
from followup import *

def study(period,reps=9999):
    rng=np.random.default_rng(35010)
    eligible=pre if period=='early' else post
    region=eligible&(H>=24)&(step!=0)
    block=(day[region]-day[region].min())//15
    signs=rng.choice([-1.,1.],(reps+1,block.max()+1))
    signs[0]=1.
    # Same feature and same-time comparison even when no headline was printed.
    codes=sorted(n[n.window=='intraday'].code.unique())
    z=n[(n.window=='intraday')&(first<len(h))].copy()
    z['idx']=first[z.index]
    scores=z.pivot_table(index='idx',columns='code',values='strength',aggfunc='max',fill_value=0).reindex(H,fill_value=0)
    label=np.column_stack([scores.values>0,scores.values>=.60])[region].astype(float)
    labels=codes+[c+' strong' for c in codes]
    controls=[core,(Q[day]&(wd>=2)).astype(float),np.log(ap/2600),v5[day],prev[day]*(wd==3),np.nan_to_num(past(24))]
    if period=='early': controls.append(old[day])
    controls+=[((wd==i)&(step==j))*1. for i,j in product(range(5),range(1,12))]
    x0=np.stack(controls,axis=1)[region]
    stats=[]
    # Ends at the same day's close at latest. Extra six-hour test may cross
    # close but cannot use labels from beyond the era boundary.
    for j in [1,3,6,12,0]:
        stop=np.minimum(H+j,12*(day+1)) if j else H+6
        use=(stop[region]<=H[eligible].max()+1)
        y=1e4*(prices[stop[region][use]]/ap[region][use]-1)
        l=label[use]
        ix=block[use]
        for k in [1,3,6,12,24]:
            move=past(k)[region][use]
            norm=move/(v5[day[region][use]]*np.sqrt(k))
            gate=(np.abs(norm)>=1)*np.sign(move)
            X=np.column_stack([x0[use],move,norm,gate,np.sign(move),abs(norm)])
            X=X/np.maximum(1e-8,np.linalg.norm(X,axis=0))
            # Score of interaction conditional on headline presence AND same
            # move without the headline. Orthogonalize the regressor and outcome.
            u,s,v=np.linalg.svd(X,full_matrices=False)
            u=u[:,s>1e-8]
            residual=lambda a:a-u@(u.T@a)
            r=residual(y)
            b=residual(l)
            a=b/(b*b).sum(0)
            e=r[:,None]-b*(a.T@r)
            for form,signal in [('linear',move),('gate',gate)]:
                xx=residual(l*signal[:,None])
                xx-=b*(a*xx).sum(0)
                obs=(l*(signal[:,None]!=0)).sum(0)
                score=np.add.reduceat(xx*e,np.r_[0,np.flatnonzero(np.diff(ix))+1],axis=0)
                assert len(score)==signs.shape[1]
                for i,c in enumerate(labels):
                    if obs[i]<25 or abs(score[:,i]).max()==0:continue
                    stats.append(([period,c,form,k,j,int(obs[i]),(xx[:,i]@r)/(xx[:,i]@xx[:,i])],score[:,i]))
    rows,arr=zip(*stats)
    arr=np.stack(arr,axis=1)
    z=signs@(arr/np.linalg.norm(arr,axis=0))
    extreme=abs(z).max(axis=1)
    df=pd.DataFrame(rows,columns=['era','code','form','look','hold','obs','slope'])
    df['score']=z[0]
    df['p']=(abs(z)>=abs(z[0])-1e-9).mean(0)
    df['maxp']=(extreme[:,None]>=abs(z[0])-1e-9).mean(0)
    df=df.sort_values('score',key=abs,ascending=False)
    print(period,len(df),'cutoff',np.quantile(extreme,.95))
    print(df.head(5).round(5).to_string(index=False))
    print(df.query("code=='MAC_in_p' and look==6 and hold in [6,0]").round(5).to_string(index=False))
    return df
if __name__=='__main__':
    tabs=[study(period) for period in ['early','late']]
    pd.concat(tabs).to_csv(OUT/'interactions.csv',index=False)
