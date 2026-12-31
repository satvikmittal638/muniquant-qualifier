"""Test the apparent $3100 tilt against nearby values and selection-free expanding estimates."""
from price_tilt import *


def main():
    lp=np.log(P[::12])
    b=Case()
    ref,_=sessions(policy(b),b)
    grid=[]
    seq=[]
    # Use the mean log price available at each opening. The first 127 days are warm-up.
    centers={str(v):np.log(v) for v in (2500,2700,2900,3000,3100,3200,3300,3500,3700,3900)}
    centers['expanding']=np.cumsum(lp)/np.arange(1,len(lp)+1)
    centers['prior250']=pd.Series(lp).rolling(250,min_periods=1).mean().to_numpy()
    for anchor,center in centers.items():
        for speed in (1,2,3):
            tilt=(-speed/252*1.e4/12*(lp-center)).repeat(12)
            pol=policy_with_tilt(tilt)
            r,q=sessions(pol,b)
            seq.append(r.reshape(-1,60))
            row=dict(center=anchor,speed=speed,mean=scores(r).mean(),wins=sum(scores(r)>scores(ref)),
                     worst=scores(r).min(),last=scores(r)[-1])
            for j in range(10):
                row['w'+str(j+1)]=scores(r)[j]-scores(ref)[j]
            grid.append(row)
    df=pd.DataFrame(grid)
    # Test pooled differences with studentized, jointly centered 10-week bootstrap.
    values=np.stack([ref.reshape(-1,60),*seq])
    mu=values.mean(2)
    ms=(values**2).mean(2)
    def from_weights(w):
        m=mu@w
        s=ms@w
        z=MULT*m/np.sqrt(s-m*m)
        return z[1:]-z[0]
    actual=from_weights(np.ones(340)/340)
    n=5000
    rng=np.random.default_rng(20261230)
    ix=(rng.integers(340,size=(n,34,1))+np.arange(10)).reshape(n,-1)%340
    weights=np.stack([np.bincount(x,minlength=340)/340 for x in ix],axis=1)
    samp=from_weights(weights)
    sd=samp.std(axis=1)
    maxes=np.max(abs(samp-actual[:,None])/sd[:,None],axis=0)
    df['pool']=actual
    df['low'],df['high']=np.quantile(samp,[.025,.975],axis=1)
    df['family_p']=(1+(maxes[:,None]>=abs(actual/sd)[None,:]).sum(0))/(n+1)
    df.to_csv(ROOT/'tilt_grid.csv',index=False)
    print(df[df.speed==2][['center','mean','wins','worst','last','pool','low','high','family_p']].round(4).to_string(index=False))
    print('best adjusted',df.family_p.min())
    # A nested expanding choice can only choose from data up to each test window.
    # Restrict anchors to values already spanned by observed prices.
    gains=df[['w'+str(j+1) for j in range(10)]].values
    for j in range(3,10):
        known=P[:STARTS[j]]
        allowed=np.array([x.isnumeric() and known.min()<=float(x)<=known.max() for x in df.center])
        best=np.argmax(np.where(allowed,gains[:,:j].mean(1),-1e6))
        print('window',j+1,'selected',df.center[best],df.speed[best],'gain',round(gains[best,j],4))

if __name__=='__main__':
    main()
