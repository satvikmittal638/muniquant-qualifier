"""Assess the time of the news response and check proposed conditioning variables."""
from critique import *
from alternatives import proposed

def impulses():
    # One observation per positive analyst day and tradable hour through 17:59.
    # Estimate a causal calendar pulse, immediate decay, or their combination.
    day,hr=np.where((pub[:,None]>0)&(np.arange(8,20)[None,:]>pub[:,None])&
                    (np.arange(8,20)[None,:]<18))
    age=hr+8-pub[day]-1
    price=R[day,hr]
    gate=np.isin(hr,[6,7]).astype(float)
    late_gate=(pub[day]==13)*np.isin(hr,[6,7,8])
    def matrix(form,life):
        impulse=np.exp(-age/life)
        extras={
            'clock':[gate,late_gate],
            'decay':[impulse],
            'joint':[gate,late_gate,impulse,impulse*gate],
            'individual':[(pub[day]==p)&(hr==h) for p in range(10,14) for h in range(3,10)]}
        return np.column_stack(extras[form]).astype(float)
    def fit(X,train,valid,penalty):
        x=X[train]
        beta=np.linalg.solve(x.T@x+np.eye(x.shape[1])*penalty,x.T@price[train])
        return X[valid]@beta
    # Outer evaluations advance one year. Refit inside each training window to select regularization.
    for form in ['clock','decay','joint','individual']:
        values=[]
        for year in [2024,2025,2026]:
            best=None
            for l in ([.5,1,2,4] if form in ['decay','joint'] else [1]):
                X=matrix(form,l)
                for alpha in [2,20,100]:
                    loss=0
                    for inner in range(2023,year):
                        valid=y[day]==inner
                        pred=fit(X,y[day]<inner,valid,alpha)
                        loss+=np.sum((pred-price[valid])**2)
                    if best is None or loss<best[0]:best=loss,l,alpha
            _,life,pen=best
            m=y[day]==year
            pred=fit(matrix(form,life),y[day]<year,m,pen)
            score=1-np.sum((price[m]-pred)**2)/np.sum(price[m]**2)
            values.append(round(score*100,3))
        print(form,'2024, 2025, 2026 forecast R2 in % vs zero',values)

def interactions(B=20000):
    # Permute whole response days within publication hour and year.
    # The late and early publication effects are thereby held fixed.
    neg=event('ANALYST_RESEARCH','intraday',False,10,13)
    am=R[:,:6].sum(1)
    pressure=np.bincount(news.day[(news.window=='intraday')&(news.pub<14)],minlength=N)
    F=np.column_stack((am<=0,neg,demand,pressure>=4,macro,ema(12,26)[6::12]<0))
    rng=np.random.default_rng(93)
    for m in [alltime&ar,post&ar,post&late]:
        x=F[m].astype(float)
        target=(R[:,6:8].sum(1)+late*R[:,8])[m]
        groups=pub[m]+y[m]*24
        cells=[np.where(groups==v)[0] for v in np.unique(groups)]
        for g in cells:
            x[g]-=x[g].mean(0)
        real=x.T@target
        sim=np.zeros((B,len(real)))
        for g in cells:
            sim+=target[g[rng.random((B,len(g))).argsort(axis=1)]]@x[g]
        sd=sim.std(0)
        peak=(abs(sim)/sd).max(1)
        pval=(1+(abs(sim)>=abs(real)).sum(0))/(1+B)
        adjusted=(1+(peak[:,None]>=abs(real/sd)).sum(0))/(B+1)
        print('interactions',m.sum(),'AM down, negative AR, demand, heavy news, macro, downtrend')
        print('unadjusted',pval.round(4),'adjusted',adjusted.round(4))
        print('AM down / up',[(sum(s),round(target[s].mean(),2)) for s in [am[m]<=0,am[m]>0]])

def walk():
    options={'v2':current,'C':4*configs['C'],'D':4*configs['D'],'E':4*configs['E'],
             'half':proposed(.5,.5)}
    # Expanding training, choosing from predeclared alternatives at year boundaries.
    for yr in range(2023,2027):
        m=(y<yr)&alltime
        # Use net dollar changes for comparability between fractional and fixed scales.
        train={k:sr(account(v)[np.repeat(m,12)]) for k,v in options.items()}
        k=max(train,key=train.get)
        vals={k:round(sr(account(v)[np.repeat(y==yr,12)]),2) for k,v in options.items()}
        print('test',yr,'past winner',k,'test scores',vals)

if __name__=='__main__':
    impulses()
    interactions()
    walk()
