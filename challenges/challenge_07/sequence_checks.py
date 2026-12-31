"""Exploratory two-day news sequences. Signals use today's 08:00 data at the latest."""
from audit import *

def run():
    gates={}
    for cat in sorted(news.category.unique()):
        for s in [True,False]:
            ac=event(cat,'after_close',s)
            for win in ['pre_open','after_close','intraday']:
                curr=event(cat,win,s)
                prior=shift(curr).astype(bool)
                # Intraday stories of the current day cannot be used at its open.
                if win!='intraday':
                    gates[f'{cat} {win} consecutive {s}']=prior&curr
                gates[f'{cat} {win} before opposite pre {s}']=prior&event(cat,'pre_open',not s)
            gates[f'{cat} after/pre opposite {s}']=ac&event(cat,'pre_open',not s)
            gates[f'{cat} after/pre same {s}']=ac&event(cat,'pre_open',s)
    for window in ['after_close','pre_open']:
        for k in sorted(news.category.unique()):
            for l in sorted(news.category.unique()):
                if k==l:continue
                gates[f'{k} {window} to {l} pre']=shift(event(k,window)).astype(bool)&event(l,'pre_open')
    # Previous-bar volume and spread changes relative to past data, known at next open.
    for name in ['avg_spread_usd','volume_lots']:
        for j in [0,11]:
            v=h[name].values[j::12]
            mu=pd.Series(v).rolling(60,min_periods=20).mean().shift().to_numpy()
            for direction in [-1,1]:
                gates[f'{name} {j+8} previous {direction}']=shift(direction*(v-mu)>0).astype(bool)
    df=pd.DataFrame(gates).loc[post]
    df=df.loc[:,df.sum().between(20,len(df)-20)]
    d=days[post]
    A=df.values.astype(float)
    Y=np.column_stack([D[post],lr[post,:6].sum(1),lr[post,6:].sum(1)])
    groups=pd.factorize(d.to_period('Q').astype(str)+d.weekday.astype(str))[0]
    cells=[np.where(groups==g)[0] for g in np.unique(groups)]
    denom=0
    for ix in cells:
        A[ix]-=A[ix].mean(0)
        Y[ix]-=Y[ix].mean(0)
        denom+=np.outer((A[ix]**2).sum(0),(Y[ix]**2).sum(0))/(len(ix)-1)
    denom=np.sqrt(denom)
    real=A.T@Y/denom
    i,j=np.unravel_index(np.argmax(abs(real)),real.shape)
    rng=np.random.default_rng(14)
    mx=[]
    for _ in range(40):
        inds=np.zeros((250,len(Y)),int)
        for ix in cells: inds[:,ix]=ix[rng.random((250,len(ix))).argsort(axis=1)]
        vals=(Y[inds].transpose(0,2,1).reshape(-1,len(Y))@A).reshape(250,3,-1).transpose(0,2,1)/denom
        mx.extend(abs(vals).max(axis=(1,2)))
    print(real.size,'tests. Peak',df.columns[i],['day','AM','PM'][j],real[i,j],
          'max p',(1+sum(np.array(mx)>=abs(real[i,j])))/10001)
    for name in ['avg_spread_usd','volume_lots']:
        v=h[name].values[::12]
        mu=pd.Series(v).rolling(60,min_periods=20).mean().shift().to_numpy()
        for m in [pre,post]:
            print(name,m.sum(),'open shock correlation with rest of day',
                  np.corrcoef((v/mu)[m&np.isfinite(mu)],lr[m&np.isfinite(mu),1:].sum(1))[0,1])
if __name__=='__main__': run()
