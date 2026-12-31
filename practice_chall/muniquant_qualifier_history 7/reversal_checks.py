"""Check same-hour lag reversals against a broad family of lag and cutoff choices."""
from audit import *

def reversal(lag=11,threshold=90):
    prev=shift(R.ravel(),lag*12)
    return -np.sign(prev)*(abs(prev)>threshold)*(hour==8)

def scan(mask,B=10000,block=10):
    rng=np.random.default_rng(81)
    lags=np.arange(1,61)
    cuts=np.arange(40,111,5)
    # Simultaneous null for 60 lags, 12 hours, 15 cutoffs. Sign-flip blocks of PnL.
    sel=np.where(mask)[0]
    rev=np.stack([shift(R.ravel(),12*l).reshape(-1,12)[sel] for l in lags])
    sig=-np.sign(rev)[:,:,:,None]*(abs(rev)[:,:,:,None]>cuts)
    pnl=(sig*R[sel][None,:,:,None]).transpose(1,0,2,3)
    pnl=pnl.reshape(len(sel),-1)
    counts=(pnl!=0).sum(0)
    blocks=np.add.reduceat(pnl,np.arange(0,len(sel),block),axis=0)
    norms=np.sqrt((blocks**2).sum(0))
    scores=blocks/np.where((norms>0)&(counts>=30),norms,np.inf)
    stat=scores.sum(0).reshape(len(lags),12,len(cuts))
    idx=np.unravel_index(np.argmax(abs(stat)),stat.shape)
    print('max',lags[idx[0]],idx[1]+8,cuts[idx[2]],stat[idx])
    target=stat[10,0,list(cuts).index(90)]
    maxima=[]
    for j in range(0,B,100):
        flips=rng.choice([-1.,1.],size=(100,len(blocks)))
        maxima.extend(abs(flips@scores).max(1))
    print('11d open 90bp',round(target,2),'adjusted p',round((1+sum(np.array(maxima)>=abs(target)))/(1+B),4))

if __name__=='__main__':
    scan(alltime)
    print(test({f'{c}bp':reversal(threshold=c) for c in range(70,111,5)}).round(2).to_string())
