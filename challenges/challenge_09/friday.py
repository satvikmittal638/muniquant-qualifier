"""Independent Thursday-close / Friday analysis. No trading calls."""
from compare import *
from research import acf,stats, corr, h
from validation import regression

dow = days.dt.weekday.to_numpy()
fri = dow==4
years = days.dt.year.to_numpy()
mask = (n.category=='PHYSICAL_DEMAND') & (n.window=='after_close') & (n.sign<0)
count = running(mask)[::12]
absent = count==0
simple = 10000*(cl[11::12]/op[::12]-1)
lag = past(D,3)
osc = -lag+.5*past(D,8)-.5*past(D,12)
sd = pd.Series(osc).expanding(min_periods=60).std().shift(1).to_numpy()
z = np.divide(osc,sd,out=np.zeros_like(sd),where=sd>0)

def verify():
    a=ix[mask]
    a=a[a>=0]
    assert np.all(a%12==0)
    df=n[mask & (ix>=0)].copy()
    valid=df[pd.to_datetime(df.tradable_from_bar).dt.weekday==4]
    assert (pd.to_datetime(valid.timestamp).dt.weekday==3).all()
    assert (pd.to_datetime(valid.timestamp).dt.hour>=20).all()
    assert (pd.to_datetime(valid.tradable_from_bar)-pd.to_datetime(valid.timestamp)).dt.total_seconds().between(8*3600,12*3600).all()
    print('Thursday timestamp checks',len(valid),'all unique trading days',valid.tradable_from_bar.nunique())
    rows=[]
    for period,ind in [('full',np.ones(N,bool)),('early',years<=2023),('late',years>=2024)]+[(str(y),years==y) for y in range(2020,2027)]:
        for label,idx in [('Mon-Thu',~fri)]+list(zip(['Mon','Tue','Wed','Thu','Fri'],[dow==i for i in range(5)])):
            ii=idx&ind
            a,b=simple[ii&absent],simple[ii&~absent]
            if min(len(a),len(b))<2:continue
            test=stats.ttest_ind(a,b,equal_var=False)
            rows.append([period,label,len(a),len(b),a.mean(),b.mean(),a.mean()-b.mean(),test.statistic,test.pvalue,(a>0).mean(),(b<0).mean(),(count[ii]>1).sum()])
    w=pd.DataFrame(rows,columns=['era','day','n_absent','n_present','mean_a','mean_p','spread','t','p','hit_a','hit_p','multiple'])
    w.to_csv(OUT/'friday_weekdays.csv',index=False)
    print(w.query("era=='full' or day=='Fri'").round(3).to_string(index=False))
    a=simple[fri&absent]
    print('Median',np.median(a),'remove five',np.sort(a)[:-5].mean(),'short strength correlation',corr(running(mask,n.strength)[::12][fri&~absent],simple[fri&~absent]))
    print('All hourly log means, absent and present')
    for cond in [absent,~absent]:
        print(R[fri&cond].mean(0).round(2))
    rng=np.random.default_rng(92)
    sims=[]
    for _ in range(100):
        b=np.argsort(rng.random((100,len(a)+sum(fri&~absent))),axis=1)
        rr=simple[fri][b]
        sims.extend(rr[:,:len(a)].mean(1)-rr[:,len(a):].mean(1))
    observed=a.mean()-simple[fri&~absent].mean()
    print('max shuffled',np.max(sims),'two-sided p with correction for finite draws',(1+sum(abs(np.array(sims))>=observed))/(len(sims)+1))
    tests=[]
    for tags,df in n[n.window!='intraday'].groupby(['category','window','sentiment']):
        ids=ix[df.index]
        missing=np.bincount(ids[ids>=0]//12,minlength=N)==0
        for k in range(5):
            idx=dow==k
            a,b=simple[idx&missing],simple[idx&~missing]
            if min(len(a),len(b))<5:continue
            t,p=stats.ttest_ind(a,b,equal_var=False)
            tests.append([*tags,k,len(a),len(b),a.mean()-b.mean(),t,p,min(1,180*p)])
    study=pd.DataFrame(tests,columns=['category','window','side','weekday','n0','n1','spread','t','p','p180']).sort_values('p')
    print(study.head(4).to_string(index=False))
    study.to_csv(OUT/'weekday_search.csv',index=False)
    # Decomposition only. For the forecasts below, train price coefficients using earlier observations.
    residual=D.copy()
    for cond in [absent,~absent]:
        residual[fri&cond]-=D[fri&cond].mean()
    print('Residual ACF',[(k,round(acf(residual,k),4)) for k in [3,8,12,20]])
    x=np.column_stack([np.ones(N),fri&absent,fri&~absent,lag,past(D,8)])
    fit=(years<=2023)&(np.arange(N)>=12)
    test=years>=2024
    coef=np.linalg.lstsq(x[fit],D[fit],rcond=None)[0]
    print('OLS coefficients',coef.round(3),'test corr',corr(x[test]@coef,D[test]))
    for era,ii in [('all',np.ones(N,bool)),('early',years<=2023),('late',test)]:
        ii=ii&(np.arange(N)>=12)
        design=np.column_stack([past(residual,k) for k in [3,8,12]]+[np.ones(N)])[ii]
        co,se=regression(residual[ii],design)
        print(era,'clean OLS',co[:3].round(3),'R2',round(corr(design@co,residual[ii])**2,4),'t',(co/se)[:3].round(2))
        idx=ii&~fri
        print('Mon-Thu demand spread by prior sign', [round(simple[idx&absent&(np.sign(lag)==sign)].mean()-simple[idx&~absent&(np.sign(lag)==sign)].mean(),1) for sign in [-1,1]])
    # Check whether the alternative signals keep contributing away from Fridays.
    for era,ii in [('early',years<=2023),('2024+',test),('2025+',years>=2025)]:
        for rule,f in [('lag3',-np.sign(lag)),('cycle',np.sign(osc)),('cycle_tail',np.sign(osc)*(abs(z)>1))]:
            idx=ii&~fri&(f!=0)
            y=f[idx]*D[idx]
            print(era,rule,'n',len(y),'gross bps',round(y.mean(),2),'t',round(hac_t(y,np.flatnonzero(idx),10),2))


def candidates():
    base,alpha=generate()
    original=base['conditional'].clip(-2,2)
    f=hourly(fri)
    a=hourly(absent)
    def replace_fridays(other,size=3):
        return np.where(f,np.where(a,size,-1.),other)
    cyc=hourly(np.sign(osc))
    tail=cyc*hourly(abs(z)>1)
    rev=hourly(-np.sign(lag))
    agree=np.where(cyc==rev,cyc,0.)
    recent=original
    weak=alpha*base['early_alone']
    # Preserve the same pre-2024 rule for otherwise identical weekday comparisons.
    blend=lambda p:(weak+(1-alpha)*p).clip(-2,2)
    return {'conditional':original,'fri_long_only':f*a*3.,'fri_only':replace_fridays(0),
        'friday_overlay':replace_fridays(recent),'friday_lag3':replace_fridays(rev),
        'friday_cycle':replace_fridays(cyc),'friday_tail':replace_fridays(tail),
        'friday_agree':replace_fridays(agree),'friday_cycle4':replace_fridays(cyc,4),
        'adaptive_cycle':replace_fridays(blend(cyc)),'adaptive_tail':replace_fridays(blend(tail)),
        'adaptive_agree':replace_fridays(blend(agree)),'adaptive_lag3':replace_fridays(blend(rev)),
        'weekday_only':np.where(f,0,original),
        'friday_overlay2':replace_fridays(recent,2),
        'friday_plus_tail':replace_fridays((recent+(1-alpha)*tail).clip(-2,2)),
        'friday_blend':replace_fridays((recent+.5*(1-alpha)*tail).clip(-2,2)),
        'friday_compact':replace_fridays((recent+.5*(1-alpha)*tail).clip(-1,1),4),
        'friday_strength':replace_fridays((recent+.5*(1-alpha)*hourly(np.tanh(z))).clip(-2,2))}


def summary():
    results=[]
    panels={}
    fs=candidates()
    for name,x in fs.items():
        normal=rolling(x,cap=4)
        panels[name]=normal.S2040
        delays=rolling(x,delay=1,cap=4)
        expensive=rolling(x,fee=2*FEE,cap=4)
        for i,label in [(0,'all'),(LATE,'post'),(N-510,'last_3')]:
            a=normal.iloc[i:]
            results.append([label,name,a.S2040.min(),a.S2040.quantile(.1),a.S2040.median(),a.net.median(),a.trades.min(),a.drawdown.max(),delays.iloc[i:].S2040.median(),expensive.iloc[i:].S2040.median(),*a.S2040.iloc[[-341,-171,-1]]])
    df=pd.DataFrame(results,columns=['period','strategy','min','p10','median','net','trades','dd','late','double','s1','s2','s3'])
    df.to_csv(OUT/'friday_compare.csv',index=False)
    print(df.query("period!='last_3'").round(3).to_string(index=False))
    pd.DataFrame(panels).assign(end=normal.end).to_csv(OUT/'friday_series.csv',index=False)

if __name__=='__main__':
    verify()
    summary()
