"""Event-level strength, signed aggregates and related falsification tests."""
from audit import *
from scipy.stats import spearmanr,ttest_ind,f_oneway
from variants import Case,run,policy,STARTS,BARS
from plateau import sessions,boot,scores


def corr(a,b):
    return np.corrcoef(a,b)[0,1]


def strengths():
    signals=(N.sentiment=='positive')
    geo=N[signals&(N.category=='GEOPOLITICS')&(N.window=='after_close')&(weekday[N.i]==1)]
    macro=N[signals&(N.category=='MACRO')&(N.window=='intraday')]
    inv=N[signals&(N.category=='INVENTORIES')&(N.window=='intraday')&(N.i>=1253*12)]
    s=geo.strength.to_numpy()
    ret=1.e4*(C[geo.i+11]/P[geo.i]-1)
    print('geo count Pearson Spearman',len(s),corr(s,ret),spearmanr(s,ret).statistic)
    print(pd.DataFrame({'s':s,'r':ret}).groupby(pd.qcut(s,5),observed=True).r.agg(['size','mean']))
    after9=1.e4*(C[geo.i+11]/P[geo.i+1]-1)
    print('geo from 09',corr(s,after9),spearmanr(s,after9).statistic)
    s=macro.strength.to_numpy()
    ret=R[macro.i]
    print('macro count linear square abs absret',len(s),corr(s,ret),corr(s*s,ret),
          corr(abs(s-.5),ret),corr(s,abs(ret)))
    for date in [year[macro.i]<2024,year[macro.i]>=2024]:
        print('macro bins',[(sum(ix),round(ret[ix].mean(),3)) for ix in [date&(s>=q)&(s<q+.25)
              for q in [0,.25,.5,.75]]])
    v=inv.i[inv.strength>=.65].to_numpy()
    print('inventory count, strong count, 3h bp & t',len(inv),len(v),edge(forward(R,3)[v]))
    group=N[N.window=='intraday']
    print('intraday strength and magnitude,volume',corr(group.strength,abs(R[group.i])),
          corr(group.strength,H.volume_lots.values[group.i]))
    signs=np.where(signals,1,-1)
    fam=Family()
    for label,values in [('count',signs),('strength',signs*N.strength.to_numpy())]:
        value=np.bincount(N.i,weights=values,minlength=L)
        for name,flag in [('overnight',hour==8),('intraday',hour!=8)]:
            for tag,which in [('full',flag),('recent',flag&(year>=2024))]:
                r=corr(value[which],Y[which])
                print(label,name,tag,'r and naive t',round(r,5),round(r*np.sqrt((which.sum()-2)/(1-r**2)),3))
            for length in [1,3,6,12,24]:
                x=pd.Series(value*flag).rolling(length,min_periods=1).sum().values
                fam.add(f'{name} {label} {length}',np.where(flag,x-x[flag].mean(),0)*Y)
    # Within-category strength comparisons remove the group's average effect.
    for z,group in N.groupby(['category','window','sentiment']):
        a=group.strength.to_numpy()
        idx=group.i.values
        for name,val in [('s',a),('squared',a*a),('ends',abs(a-.5)),('top',a>.75)]:
            for length in (1,3,12):
                x=np.bincount(idx,weights=val-val.mean(),minlength=L)
                fam.add(f'{z} {name} h{length}',x*forward(Y,length))
    fam.test('strength_tests')
    ng=N.category!='GEOPOLITICS'
    plus=np.bincount(N.i[ng&signals],minlength=L)
    minus=np.bincount(N.i[ng&~signals],minlength=L)
    clean=(plus>=2)&(minus==0)&(hour==8)
    print('opening all-positive non GEO',sum(clean),edge(R[clean]),edge(Y[clean]))
    return clean,macro


def quirks():
    zero=shift(C==P)==1
    print('zero return next hour',zero.sum(),edge(Y[zero]))
    frac=(P%1==.5)
    print('half tick minus whole',Y[frac].mean()-Y[~frac].mean(),ttest_ind(Y[frac],Y[~frac]))
    print('last digit',f_oneway(*[Y[P.astype(int)%10==k] for k in range(10)]))
    d=Y.reshape(-1,12).sum(1)
    p=[f_oneway(*[d[np.arange(len(d))%k==j] for j in range(k)]).pvalue for k in range(2,31)]
    print('periodicity min p, # under .05',min(p),sum(np.array(p)<.05))
    for tag,which,h in [('long',T&~G,3),('short',T&G,7)]:
        daily=R.reshape(-1,12)[which[::12]]
        x=daily[:,:h].sum(1)
        y=daily[:,h:].sum(1)
        for name,v in [('start',x),('full',x+y)]:
            a,b=np.quantile(v,[.05,.95])
            use=(v>=a)&(v<=b)
            print('split',tag,name,'full and trimmed r',corr(x,y),corr(x[use],y[use]))
    for k in [0,1,2,3,4]:
        ix=np.flatnonzero(weekday[::12][:-1]==k)
        print('day to next',k,corr(d[ix],d[ix+1]))
    clean=N[(N.window=='intraday')&~((N.category.isin(['MACRO','INVENTORIES']))&(N.sentiment=='positive'))]
    counts=np.bincount(clean.i,minlength=L)
    print('3+ background',sum(counts>=3),edge(R[counts>=3]),edge(Y[counts>=3]))
    repeated=clean[clean.duplicated('timestamp',False)]
    print('same minute grouped',repeated.timestamp.nunique(),repeated.groupby('timestamp').sentiment.nunique().value_counts().to_dict())
    # Alternative clean sample excludes Tuesdays, current macro and all three inventory bars.
    ok=~T&~M&~V&~np.roll(V,1)&~np.roll(V,2)
    ok[:2]=False
    pair=N[N.duplicated('timestamp',False)&ok[N.i]]
    print('clean repeated times',pair.groupby('timestamp').sentiment.nunique().value_counts().to_dict())
    for use in ['first','last']:
        sub=pair.drop_duplicates('timestamp',keep=use)
        print('same time direction',use,edge(R[sub.i]*np.where(sub.sentiment=='positive',1,-1)))
    burst=(np.bincount(N.i,minlength=L)>=3)&ok&(hour!=8)
    print('clean burst',sum(burst),edge(R[burst]),[R[burst&(year==yr)].mean() for yr in [2022,2023]])
    return burst


def additions(clean,macro,bg):
    case=Case()
    pol=policy(case)
    raw,_=sessions(pol,case)
    parent=scores(raw)
    m=np.zeros(L)
    m[macro.i]=np.sign(macro.strength-.5)
    for label,signal in [('macro tilt',m),('positive open',clean),('3+ background',bg)]:
        sim,_=sessions(pol,case,signal)
        print(label,'mean wins interval',scores(sim).mean(),sum(scores(sim)>parent),np.quantile(boot(sim)-boot(raw),[.025,.975]))


if __name__=='__main__':
    a,m=strengths()
    additions(a,m,quirks())
