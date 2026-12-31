"""Test lagged-price effects under a directionally random market.
Randomize the sign of each full daily move and recompute ALL past-return
features from that path. Compare absolute daily self-normalized scores.
"""
from data13 import *
from overlay import base_positions
K=(1,2,3,4,5,6,7,8,10,15,20,30,40,60,80,100)
CUTS=(0.,.25,.5,.75,1.,1.5)
VOL=pd.Series(V).shift().rolling(15).mean().fillna(135).to_numpy()

def position(n,cut,mask=3):
    a=pd.Series(Y).shift().rolling(n).sum().fillna(0).values
    return (-np.sign(a)*(abs(a)>cut*VOL*np.sqrt(n))*((mask>>W)&1)).astype(int)

def tests():
    seed=np.random.default_rng(377)
    res=[];mx=[];fixed=[];all_days=[]
    masks=((np.arange(1,32)[:,None]>>np.arange(5))&1).astype(np.float32)
    for batch in range(40):
        r=Y[None,:]*seed.choice([-1.,1.],size=(100,len(Y)))
        if batch==0:r[0]=Y
        cs=np.c_[np.zeros(len(r)),r.cumsum(axis=1)]
        high=np.zeros(len(r))
        for k in K:
            a=(cs[:,k:-1]-cs[:,:-1-k])
            a=np.pad(a,((0,0),(k,0)))
            for cut in CUTS:
                p=-np.sign(a)*(abs(a)>VOL*cut*np.sqrt(k))
                day=(p*r)[:,36:].reshape(len(r),-1,5)
                sums=day.sum(1)@masks.T
                square=(day**2).sum(1)@masks.T
                t=sums/np.sqrt(np.maximum(square,1e-8))
                high=np.maximum(high,abs(t).max(axis=1))
                if k==4 and cut==.5:fixed.append(t[:,2])
                if k==3 and cut==.5:all_days.append(t[:,30])
                if batch==0:
                    res.append(dict(days=k,cut=cut,early_week=t[0,2],all_days=t[0,30],
                                    best=abs(t[0]).max(),mask=abs(t[0]).argmax()+1))
        mx.append(high)
    mx=np.concatenate(mx)
    for label,out in [('Mon/Tue four days',fixed),('all days three days',all_days)]:
        out=np.concatenate(out)
        print(label,'gross score',out[0],'fixed p',np.mean(abs(out)>=abs(out[0])),
              'family p',np.mean(mx>=abs(out[0])))
    print('best',mx[0],'p',np.mean(mx>=mx[0]))
    pd.DataFrame(res).to_csv(OUT/'reversal_search.csv',index=False)
    pd.DataFrame(dict(maximum=mx,early_week=np.concatenate(fixed),all_days=np.concatenate(all_days))).to_csv(OUT/'reversal_null.csv',index=False)
    rows=[]
    for start in FOLDS:
        base,old=base_positions(start)
        for k,mask in [(3,3),(4,3),(3,31),(3,23)]:
            for cut in [.25,.5,.75]:
                p=position(k,cut,mask)[start:start+170]
                for label,lots in [('alone',p),('combined',np.where(old,base,base+p)),('base',base)]:
                    if mask!=3 and label=='combined':
                        lots=np.where(old,base,np.clip(lots,-3,2))
                    hourly=np.repeat(lots,12)
                    hourly[0]=0
                    rows.append(dict(start=start,days=k,mask=mask,cut=cut,model=label,
                                **metrics(hourly.reshape(-1,12),start)))
    df=pd.DataFrame(rows)
    print(df.query('days==4 and cut==0.5').pivot(index='start',columns='model',values=['net_pct','hourly_sr']).round(4))
    df.to_csv(OUT/'reversal.csv',index=False)

if __name__=='__main__':tests()
