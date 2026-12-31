"""Search for information beyond the active rule. Exploratory residual tests.
Whole-week multipliers preserve correlation across candidates and trading hours.
"""
from data13 import *
from features import features

def residual_test(X,y,controls):
    # Orthogonalize both the predictors and the target against the weekday
    # and active signal. The scaled score clusters the numerator by week.
    L=len(y)
    Z=np.column_stack([np.ones(L),controls])
    vals=X.to_numpy(dtype=float)
    x=vals-Z@np.linalg.lstsq(Z,vals,rcond=None)[0]
    target=y-Z@np.linalg.lstsq(Z,y,rcond=None)[0]
    g=(x*target[:,None]).reshape(L//5,5,-1).sum(axis=1)
    norm=np.linalg.norm(g,axis=0)
    keep=(norm>1e-5)&((abs(g)>1e-6).sum(axis=0)>=15)
    return pd.DataFrame(g[:,keep]/norm[keep],columns=X.columns[keep])

def screen():
    x=features()
    for d in (340,450):
        flag=np.eye(5)[W[-d:]]
        control=np.column_stack([flag,P[-d:]])
        numerator=residual_test(x.iloc[-d:],Y[-d:],control)
        intraday=[]
        for j in range(1,12):
            past=R[:,:j].sum(axis=1)
            future=Y-past
            v=pd.Series(V).rolling(15).mean().shift().fillna(130).values
            flow=pd.DataFrame({'change':past,'last':R[:,j-1],'direction':np.sign(past),
                               'vol':np.sqrt((R[:,:j]**2).sum(1)),
                               'trend':past*P,'lateweek':past*(W>=2),
                               'earlyweek':past*(W<2),'energy':S,'position':P,
                               'offset':past-12*P,'height':np.abs(past)})
            for k in [.5,1.,1.5]:
                flow[f'extreme{k}']=np.sign(past)*(abs(past)>k*v*np.sqrt(j/12))
            f=N[(N.window=='intraday')&(N.tradable_from_bar.dt.hour<=8+j)]
            for c,n in f.groupby('category'):
                for how,chunk in [('all',n),('new',n[n.tradable_from_bar.dt.hour==8+j])]:
                    a=chunk.groupby('when')
                    for col,op in [('strength','size'),('signed','sum'),('sign','sum')]:
                        flow[f'{c}_{how}_{col}']=a[col].agg(op).reindex(D.index,fill_value=0)
            flow=flow.add_prefix(f'from_{j+8:02d}_')
            intraday.append(residual_test(flow.iloc[-d:],future[-d:],control))
        for name,g in [('opening',numerator),('intraday',pd.concat(intraday,axis=1))]:
            rng=np.random.default_rng(202613)
            flip=rng.choice([-1,1],size=(4999,len(g))).astype('f')
            mx=abs(flip@g.to_numpy().astype('f')).max(axis=1)
            observed=g.sum()
            statistics=pd.DataFrame(dict(t=observed,p_adjusted=[
                (1+sum(mx>=abs(v)))/5000 for v in observed]))
            statistics=statistics.sort_values('t',key=abs,ascending=False)
            print(name,d,len(statistics),'tests',statistics.head(6).round(3).to_string())
            statistics.to_csv(OUT/f'{name}_residual_{d}.csv')

if __name__=='__main__':screen()
