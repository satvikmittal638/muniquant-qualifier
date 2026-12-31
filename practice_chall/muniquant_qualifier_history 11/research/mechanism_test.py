"""Forward prediction audit and controlled 170-day resimulations. No network."""
from deep_check import (V,R,Y,CORE,macro,TEST,BREAK,N,START,DATES,price,VW,LOT_T,COST,HERE,X,
                        strengths,thu,missing,up)
from transitions import trade
from macro_audit import options
from scipy.stats import ttest_ind,chi2
import numpy as np
import pandas as pd

def forward():
    day=np.arange(N)
    for label,lo,hi in [('early',0,BREAK),('recent',BREAK,N),('2025',1048,1309),('2026',1309,N)]:
        use=(day>=lo)&(day<hi)&~CORE
        scores={}
        for key,x in strengths.items():
            if key.endswith('intraday'):
                continue
            a=x.to_numpy()>0
            if min(sum(use&a),sum(use&~a))>=10:
                scores[key]=ttest_ind(Y[use&a],Y[use&~a],equal_var=False).statistic
        ordered=sorted(scores,key=lambda k:abs(scores[k]),reverse=True)
        print(label,len(scores),'rank',ordered.index('MACRO negative pre_open')+1,'leader',ordered[0])
    # Train in 2025 and freeze for 2026. Refit for the 351/170 chronological split.
    # Compare predictors of day returns. All model feature choices are retrospective.
    for lo,split in [(1048,1309),(BREAK,TEST)]:
        tr=slice(lo,split)
        te=slice(split,N)
        print('train before',DATES.iloc[split])
        models={'core':np.column_stack([np.ones(N),CORE]),
                'additive':np.column_stack([np.ones(N),CORE,macro]),
                'idle only':np.column_stack([np.ones(N),CORE,macro&~CORE]),
                'interaction':np.column_stack([np.ones(N),CORE,macro,macro&CORE])}
        for name,z in models.items():
            coef=np.linalg.lstsq(z[tr],Y[tr],rcond=None)[0]
            err=(Y[te]-z[te]@coef)**2
            if name=='core':
                reference=err
            gain=1-err.mean()/reference.mean()
            print(name,'fit',coef.round(2),'relative MSE reduction',round(gain,5))
    # Leverage-robust interaction test with the redundant Thursday x Thursday-without-policy term excluded.
    for lo,hi in [(0,BREAK),(0,522),(522,BREAK),(BREAK,N)]:
        x=X[lo:hi].astype(float)
        z=np.column_stack([x]+[x[:,j]*x[:,k] for j in range(1,6) for k in range(j+1,6) if (j,k)!=(1,2)])
        y=Y[lo:hi]
        inv=np.linalg.inv(z.T@z)
        b=inv@z.T@y
        leverage=(z*(z@inv)).sum(1)
        meat=z*((y-z@b)/(1-leverage))[:,None]
        cov=inv@meat.T@meat@inv
        print('joint HC3',lo,hi,round(chi2.sf(b[6:]@np.linalg.solve(cov[6:,6:],b[6:]),9),5),
              'Thu w/o policy x two up days n',sum((thu&missing&up)[lo:hi]),'coef',round(b[10],2))

def paths(r,idx,start,seed,weight):
    # Price path evolves one tick at a time, $0.50 grid, same strategy across simulations.
    m,nd=idx.shape
    eq=np.full(m,START)
    px=np.broadcast_to(start,m).astype(float).copy()
    var=np.broadcast_to(seed,m).astype(float).copy()
    pos=np.zeros(m)
    pnl=np.zeros((m,nd*12))
    entered=np.zeros(m)
    for j in range(nd):
        sigma=np.zeros(m)
        active=CORE[idx[:,j]]
        for k in range(12):
            i=j*12+k
            if i==1 or (i>0 and k==0):
                units=eq/(px*LOT_T*(1+COST))
                scale=np.where(active,.2,.2*weight*macro[idx[:,j]])
                desired=np.minimum(np.minimum(5,np.floor(.25*units)),np.rint(units*scale*(900/np.maximum(var,1))**.75))
                want=np.where(active,-desired,desired)
            if i>0 and (i<=2 or k<=1):
                delta=np.clip(want-pos,-5,5)
                fee=np.abs(delta)*px*LOT_T*COST
                pnl[:,i-1]-=fee
                eq-=fee
                entered+=((pos+delta)!=0)&((pos+delta)*pos<=0)
                pos+=delta
            nxt=np.maximum(.5,np.rint(2*px*(1+r[:,j,k]/1.e4))/2)
            sigma+=((nxt/px-1)*1e4)**2
            pnl[:,i]=pos*LOT_T*(nxt-px)
            eq+=pnl[:,i]
            px=nxt
        var+=2/9*(sigma/12-var)
    pnl[:,-1]-=np.abs(pos)*px*LOT_T*COST
    hours=pnl/(START+np.cumsum(pnl,axis=1)-pnl)
    return hours.mean(1)/hours.std(1,ddof=1),pnl.sum(1),entered

def stress():
    # Exact equality against the historical simulator on three disjoint qualifier-length paths.
    for lo in [1056,1226,TEST]:
        seed=900.
        for v in V[lo-60:lo]:
            seed+=2/9*(v-seed)
        for weight,model in [(0,'core'),(.25,'quarter')]:
            idx=np.arange(lo,lo+170)[None,:]
            sr,gain,count=paths(R[idx],idx,price[lo*12-1],seed,weight)
            ref=trade(lo,lo+170,forced=macro,**options[model])[1]
            assert np.allclose([sr[0],gain[0]/START,count[0]],[ref['sr'],ref['net'],ref['trades']],atol=1.e-9,rtol=0)
    print('six historical paths matched')
    rng=np.random.default_rng(1566)
    # Recenter the idle paths separately by hour and MACRO status, retain the
    # historical production path. Reinject a specified gross MACRO move.
    r=R.copy()
    idle=(np.arange(N)>=BREAK)&~CORE
    for group in [idle&macro,idle&~macro]:
        r[group]-=r[group].mean(0)
    shape=R[:BREAK][~(thu|macro|up|CORE)[:BREAK]].var(0)
    shape=shape/shape.sum()
    seed=900.
    for v in V[-60:]:
        seed+=2/9*(v-seed)
    records=[]
    for width in [10,30]:
        # Paired simulations. Adjacent dates remain together in each block.
        chunks=[]
        for rep in range(8):
            idx=(rng.integers(0,N-BREAK,size=(500,1+169//width,1))+np.arange(width)).reshape(500,-1)[:,:170]%(N-BREAK)+BREAK
            for effect in [0,10,20,30,40]:
                sim=r[idx]+(macro&~CORE)[idx,None]*effect*shape
                s0,p0,t0=paths(sim,idx,price[-1],seed,0.)
                s,p,t=paths(sim,idx,price[-1],seed,.25)
                chunks.append(pd.DataFrame(dict(bp=effect,delta=s-s0,profit=p-p0,under=(t0<8)|(t<8))))
        for effect,df in pd.concat(chunks).groupby('bp'):
            z=df.delta
            records.append(dict(block=width,bp=effect,n=len(df),mean=z.mean(),median=z.median(),win=(z>0).mean(),
                               q05=z.quantile(.05),q95=z.quantile(.95),profit=df.profit.mean(),under8=df.under.sum()))
    result=pd.DataFrame(records)
    result.to_csv(HERE/'generator_scenarios.csv',index=False)
    print(result.round(5).to_string(index=False))

if __name__=='__main__':
    forward()
    stress()
