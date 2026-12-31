"""Stratified permutation tests and paired moving block bootstrap. Descriptive, post-selection."""
from audit import *
from itertools import product

def event_panel():
    keys={}
    for cat in sorted(news.category.unique()):
        for window in ['after_close','pre_open','intraday']:
            for sign in [None,True,False]:
                key=cat[:3]+window[0]+{True:'+',False:'-',None:'*'}[sign]
                keys[key]=event(cat,window,sign,0,13 if window=='intraday' else 23)
    for a,b in [(10,13),(10,12),(13,13)]:
        for cat in sorted(news.category.unique()):
            for sign in [None,True,False]:
                key=cat[:3]+str(a)+'-'+str(b)+{True:'+',False:'-',None:'*'}[sign]
                keys[key]=event(cat,'intraday',sign,a,b)
    return pd.DataFrame(keys)

def permutations(m,count=20000,seed=27):
    # Each shuffle relabels complete return days among matching weekdays in the same quarter.
    # All tests see the same shuffles. Studentization uses the exact conditional null variance.
    idx=days[m]
    groups=pd.factorize(idx.to_period("Q").astype(str)+idx.weekday.astype(str))[0]
    cells=[np.where(groups==g)[0] for g in np.unique(groups)]
    events=event_panel().loc[m]
    events=events.loc[:,events.sum()>=12]
    A=events.values.astype(float)
    periods=[(8,9),(8,11),(8,14),(8,20),(14,15),(14,16),(14,17),(14,18),(14,20)]
    B=np.array([1e4*(cl[b-9::12]/op[a-8::12]-1) for a,b in periods]).T[m]
    valid=np.array([[a>=14 or key[3] in 'ap' for a,b in periods] for key in events])
    variance=0
    for ix in cells:
        A[ix]-=A[ix].mean(0)
        B[ix]-=B[ix].mean(0)
        variance+=np.outer((A[ix]**2).sum(0),(B[ix]**2).sum(0))/max(len(ix)-1,1)
    denom=np.sqrt(variance)
    stat=(A.T@B)/denom
    focus=[('MACa*',(8,20)),('ANA10-13+',(14,16)),('ANA13-13+',(14,17)),('ANA13-13+',(14,15))]
    which=[(events.columns.get_loc(key),periods.index(ab)) for key,ab in focus]
    rng=np.random.default_rng(seed)
    values=[]
    peaks=[]
    for start in range(0,count,250):
        size=min(250,count-start)
        inds=np.zeros((size,len(idx)),int)
        for ix in cells:
            inds[:,ix]=ix[rng.random((size,len(ix))).argsort(axis=1)]
        # One big matrix multiplication per batch.
        sim=(B[inds].transpose(0,2,1).reshape(-1,len(idx))@A).reshape(size,len(periods),-1).transpose(0,2,1)/denom
        peaks.extend(np.max(np.abs(sim)*valid,axis=(1,2)))
        values.append(np.column_stack([sim[:,i,j] for i,j in which]))
    values=np.abs(np.vstack(values))
    print(f'{count} day permutations, {valid.sum()} eligible tests, {len(idx)} days')
    for k,(i,j) in enumerate(which):
        t=stat[i,j]
        raw=(1+sum(values[:,k]>=abs(t)))/(count+1)
        adj=(1+sum(np.asarray(peaks)>=abs(t)))/(count+1)
        print(f'{focus[k]} z={t:.2f} raw={raw:.5f} max-adjusted={adj:.5f}')
    print('Top',[(events.columns[i],periods[j],round(stat[i,j],2)) for i,j in
                  zip(*np.unravel_index(np.argsort((abs(stat)*valid).ravel())[-5:],stat.shape))])

def bootstrap(grid,mask,length=10,B=10000,seed=23):
    """Resample contiguous days jointly. The first result column is the reference strategy."""
    rng=np.random.default_rng(seed)
    daily=np.stack([account(v).reshape(-1,12)[mask] for v in grid.values()],axis=-1)
    mean=daily.mean(1)
    square=(daily**2).mean(1)
    size=len(daily)
    output=[]
    for offset in range(0,B,100):
        start=rng.integers(size,size=(100,(size+length-1)//length))
        inds=((start[:,:,None]+np.arange(length))%size).reshape(100,-1)[:,:size]
        mu=mean[inds].mean(axis=1)
        sd=np.sqrt(square[inds].mean(axis=1)-mu**2)
        output.append(mu/sd*np.sqrt(3024))
    boot=np.vstack(output)
    change=boot-boot[:,:1]
    return pd.DataFrame(np.column_stack((np.quantile(boot,[.025,.5,.975],axis=0).T,
                                         np.quantile(change,[.025,.5,.975],axis=0).T,
                                         (change>0).mean(0))),
                        index=grid,columns=['lo','mid','hi','deltaLo','delta','deltaHi','pBetter'])

if __name__=='__main__':
    for m in [alltime,rec,post]:
        permutations(m)
