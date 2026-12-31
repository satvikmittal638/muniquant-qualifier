"""Is a lunch fade or closing boost stronger than arbitrary clock effects?"""
from audit import *
from scipy.stats import ttest_ind, ttest_1samp, chisquare

lunch=np.isin(hour,[12,13])
active=np.isin(hour,[9,10,11,14,15,16,17,18])
close=hour==19
signals={'long':(T&~G&~M,1),'short':(T&G&~M,-1),'macro':(M,1)}
vol=H.volume_lots.to_numpy()


def contrasts():
    groups={}
    for tag,(event,side) in signals.items():
        print(tag)
        for mask in [I>=0,year<2024,year>=2024]:
            a,b,c=[R[event&mask&group] for group in (lunch,active,close)]
            print('means, Welch t/p',np.round([a.mean(),b.mean(),c.mean(),*ttest_ind(a,b,equal_var=False)],4))
        print('volume ratio',vol[event&lunch].mean()/vol[event&active].mean())
        groups[tag]=(event,side*R)
    pooled=M|(T&~M)
    direction=np.where(T&G&~M,-1,1)
    groups['pooled']=(pooled,direction*R)
    a=groups['pooled'][1][pooled&close]
    b=groups['pooled'][1][pooled&active]
    print('pooled close and active, Welch',np.round([a.mean(),b.mean(),*ttest_ind(a,b,equal_var=False)],4))
    # Paired comparison, equal weight on each Tuesday, omit days with no eligible lunch observations.
    event=signals['long'][0]
    pairs=[np.nanmean(np.where(event&q,R,np.nan).reshape(-1,12)[(T&~G)[::12]],axis=1) for q in (lunch,active)]
    print('paired long days, difference and t/p',len(pairs[0]),(pairs[0]-pairs[1]).mean(),
          ttest_1samp(pairs[0]-pairs[1],0))
    for v in (SD,VAR,np.repeat(VAR[::12],12)):
        z=v<=np.median(v)
        print('macro, low-high vol split',R[M&z].mean(),R[M&~z].mean(),ttest_ind(R[M&z],R[M&~z],equal_var=False))
    # Compare each clock interval with the fixed active group, excluding overlaps.
    # For the pooled test remove signal-specific means so different frequencies cannot shift the result.
    family=Family()
    for label,(event,vals) in groups.items():
        v=vals.copy()
        for flag,_ in signals.values():
            v[flag]-=v[flag].mean()
        for width in (1,2):
            for h in range(8,21-width):
                sel=(hour>=h)&(hour<h+width)
                a=event&sel
                b=event&~sel&active
                if a.any() and b.any():
                    family.add(f'{label} {h} width {width}',v*(a/a.sum()-b/b.sum()))
    tests=family.test('clock_effects')
    print(tests[tests.test.isin(['long 12 width 2','pooled 19 width 1'])].to_string(index=False))


def calendar():
    fam=Family()
    date=D.date
    print('third Wednesday full-day residual bp',edge(Y.reshape(-1,12).sum(1)[
        (date.dt.weekday==2)&date.dt.day.between(15,21)]))
    dY=Y.reshape(-1,12).sum(1)
    for name,mask in [('thirdWed',(date.dt.weekday==2)&date.dt.day.between(15,21)),
                      ('first',date.dt.month!=date.shift().dt.month),
                      ('last',date.dt.month!=date.shift(-1).dt.month),
                      ('firstQuarter',date.dt.quarter!=date.shift().dt.quarter),
                      ('lastQuarter',date.dt.quarter!=date.shift(-1).dt.quarter)]:
        for j in (-1,0,1):
            m=mask.shift(j,fill_value=False).to_numpy(copy=True)
            m[[0,-1]]=False
            fam.add(f'{name} {j}',Y*np.repeat(m,12))
    for j in range(5):
        fam.add(f'week {j+1}',Y*np.repeat(((date.dt.day.values-1)//7==j),12))
    grid=Family()
    for w in range(5):
        for h in range(8,20):
            m=(weekday==w)&(hour==h)
            grid.add(f'{w} {h}',Y*m)
            if w==4 and h==15:
                for x in [R,Y]:
                    print('Friday 15, mean t, split, net short bp',edge(x[m]),x[m&(year<2024)].mean(),
                          x[m&(year>=2024)].mean(),-x[m].mean()-5)
    grid.test('weekday_hours')
    # A causal test of conflicting sentiment, based on headlines released so far that day.
    conflict=np.zeros(L,bool)
    for cat,g in N.groupby('category'):
        print('minute p',cat,round(chisquare(np.bincount(g.timestamp.dt.minute,minlength=60)[1:]).pvalue,4))
        pos=np.isin(I,g.i[g.sentiment=='positive'])
        neg=np.isin(I,g.i[g.sentiment=='negative'])
        sofar=lambda a:np.maximum.accumulate(a.reshape(-1,12),axis=1).ravel()
        conflict|=(pos&sofar(neg))|(neg&sofar(pos))
        for thresh in (.8,.85,.9,.15):
            tail=g.strength>=thresh if thresh>.5 else g.strength<=thresh
            for sign in ('positive','negative'):
                a=np.isin(I,g.i[tail&(g.sentiment==sign)])
                for k in (1,3):
                    fam.add(f'{cat} {sign} {thresh} h{k}',a*forward(Y,k))
    print('Conflict n, residual',conflict.sum(),edge(Y[conflict]))
    fam.add('conflict',conflict*Y)
    for n in (3,6):
        quiet=shift(pd.Series(ANY).rolling(n).sum())==0
        fam.add(f'quiet {n}',quiet*Y)
    am=(C[1::12]/P[::12]-1)
    print('opening vs rest',np.corrcoef(am,C[11::12]/P[2::12]-1)[0,1])
    for k in [2,3,4,5]:
        for s in [-1,1]:
            flag=np.sign(D.close-D.open)==s
            streak=shift(flag.rolling(k).sum())==k
            fam.add(f'streak {s} {k}',Y*np.repeat(streak,12))
            if k==4 and s==1:
                print('four-day up streak',sum(streak),edge(dY[streak]))
    fam.test('calendar_tails')


if __name__=='__main__':
    contrasts()
    calendar()
