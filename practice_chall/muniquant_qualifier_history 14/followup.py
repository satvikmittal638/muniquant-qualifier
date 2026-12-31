"""Direct checks of the proposed calendar, event-count and price refinements."""
from scipy.stats import fisher_exact,binom
from audit import *
from variants import Case, cases, run, policy, STARTS, BARS, MULT, ou
from validation import fixed_series, path, clip_targets


def calendar():
    data=[]
    count=[]
    Tue_mean=np.where(T,np.where(G,R[T&G].mean(),R[T&~G].mean()),0)
    # Fixed pooled means are for residual diagnostics only.
    for (cat,window,sent),z in N.groupby(['category','window','sentiment']):
        n=np.bincount(z.i//12,minlength=len(D))
        for w in range(5):
            same=D.date.dt.weekday.to_numpy()==w
            a,b=np.sum(n[same]>=2),np.sum(n[~same]>=2)
            p=fisher_exact([[a,same.sum()-a],[b,(~same).sum()-b]],alternative='less').pvalue
            count.append((cat,window,sent,w,a,b,p,min(1.,270*p)))
            # Overnight -> conditional mean difference, intraday -> first tradable hour.
            sig=flags(cat,window,sent)
            scores=[]
            for yr in [(2020,2023),(2024,2026)]:
                ix=(year>=yr[0])&(year<=yr[1])&(weekday==w)
                x=R-Tue_mean
                if window=='intraday':
                    pnl=x*ix*sig
                else:
                    avg=daily(sig)[ix].mean()
                    pnl=x*ix*(daily(sig).astype(float)-avg)
                scores.append(stat(by_week(pnl)))
            data.append((cat,window,sent,w,*scores))
    counts=pd.DataFrame(count,columns=['category','window','sentiment','weekday','repeat_days','other_repeats','p','p270'])
    counts.sort_values('p').to_csv(ROOT/'headline_counts.csv',index=False)
    print(counts.nsmallest(3,'p').to_string(index=False))
    frame=pd.DataFrame(data,columns=['category','window','sentiment','weekday','early','late'])
    frame['same_sign']=(frame.early*frame.late)>0
    frame['min_stat']=np.minimum(abs(frame.early),abs(frame.late))*frame.same_sign
    frame=frame.sort_values('min_stat',ascending=False)
    print(frame.head(6).round(3).to_string(index=False))
    frame.to_csv(ROOT/'weekday_scan.csv',index=False)
    print('Year, short Tuesdays, opening bar, 9-close, full day')
    for k in range(2020,2027):
        sel=(T&G&(year==k))[::12]
        print(k,sel.sum(),np.round([R[::12][sel].mean(),1e4*(C[11::12]/P[1::12]-1)[sel].mean(),
                                      1e4*(C[11::12]/P[::12]-1)[sel].mean()],2))
    print('Paired 08 vs later',edge(R[(T&G)&(hour==8)]-R[T&G&(hour>8)].reshape(-1,11).mean(1)))


def contamination():
    # Subtract exact pooled Tuesday group means as requested. Also exclude all transitions touching Tuesday.
    x=R-np.where(T,np.where(G,R[T&G].mean(),R[T&~G].mean()),0)
    normal=~T & ~shift(T.astype(int)).astype(bool)
    vol=H.volume_lots/H.volume_lots.groupby([hour,ANY]).transform(lambda s:s.expanding(10).mean())
    high=shift(vol)>1.31
    per=[]
    for period in H.timestamp.dt.to_period('Q').unique():
        mask=(H.timestamp.dt.to_period('Q')==period).values&normal
        if mask.sum()<100:
            continue
        per.append([str(period),np.corrcoef(shift(x)[mask],x[mask])[0,1],
                    np.corrcoef(shift(Y)[mask],Y[mask])[0,1]])
    df=pd.DataFrame(per,columns=['quarter','nonTuesday','residual'])
    df.to_csv(ROOT/'quarterly.csv',index=False)
    print('Late quarters',df.tail(12).round(4).to_string(index=False))
    lag=shift(R)
    tests={'lag':np.ones(L,bool),'hiVol':high,'17':hour==17,'17 pos':(hour==17)&(lag>49),
           '17 big':(hour==17)&(abs(lag)>50),'hiVol big':high&(abs(lag)>50)}
    for label,sub in tests.items():
        for start,stop in [(2020,2023),(2024,2026),(2020,2026)]:
            mask=normal&sub&(year>=start)&(year<=stop)
            trade=np.sign(lag)*mask
            gross=trade*R
            cost=abs(trade-shift(trade))*2.5
            print(label,start,stop,'n',mask.sum(),'rho/rho residual/gross/net/t net',
                  np.round([np.corrcoef(shift(x)[mask],x[mask])[0,1],np.corrcoef(shift(Y)[mask],Y[mask])[0,1],
                            gross[mask].mean(),(gross-cost).sum()/mask.sum(),stat(by_week(gross-cost))],4))
    print('ML volume thresholds rely on prior bar lot volume. Feed must expose a comparable series.')
    # Test the incremental return of one lot on a 17h continuation and 2 lots on high-volume continuation.
    b=Case()
    pol=policy(b)
    additions={'base':np.zeros(L),'17 directional':np.sign(lag)*(hour==17),
               '17 positive':(lag>49)*(hour==17),'17 large':np.sign(lag)*(hour==17)*(abs(lag)>50),
               'volume':2*np.sign(lag)*high,'volume big':2*np.sign(lag)*high*(abs(lag)>50)}
    for name,extra in additions.items():
        s=np.array([run(pol,b,k,k+BARS,extra=extra)['sr170'] for k in STARTS])
        print(name,'mean',round(s.mean(),3),'windows',s.round(2))


def concentration():
    ix=I>=STARTS[0]
    mask=ix&T&~G&M
    frame=pd.read_csv(ROOT/'rolling.csv',parse_dates=['start'])
    base=frame[(frame.rule=='Live')&(frame.start>=D.date.iloc[127])]
    dates=D.date.searchsorted(base.start)
    n=np.array([(T&~G)[k*12:(k+170)*12:12].sum() for k in dates])
    print('Rolling starts, r, slope, <=4 frequency, fitted iid <=4',len(n),
          np.corrcoef(n,base.sr)[0,1],np.polyfit(n,base.sr*MULT,1)[0],np.mean(n<=4),binom.cdf(4,34,77/365))
    for label in ['actual','skip 08 short','13 cap two clips','13 cap ideal']:
        b=cases()[label]
        pol=policy(b)
        q=np.zeros(L,int)
        for k in STARTS:
            q[k:k+BARS]=run(pol,b,k,k+BARS,record=True)[1]
        before=shift(q)
        original=(ix&T&~G&~M)
        print(label,'avg normal long, avg burst, burst count, at cap, unchanged',
              round(q[original].mean(),2), round(q[mask].mean(),2),mask.sum(),sum(q[mask]==b.cap),
              sum(q[mask]==before[mask]))
    for name,mask in [('long pulse',T&~G&M),('short pulse',T&G&M),('ordinary pulse',~T&M)]:
        print(name,mask.sum(), edge(R[mask]))
    print('Raw normalized daily volatility autocorrelation',
          [round(pd.Series(R.reshape(-1,12).std(1)).autocorr(k),4) for k in (1,10,20)])


def ou_checks():
    for days in [120,180,250,320]:
        for th in [1.,1.5,2.]:
            q=ou(days,th)
            trips=np.count_nonzero((q!=0)&(shift(q)!=q))
            vals=[]
            for yr in range(2021,2027):
                s=np.flatnonzero(year==yr)
                vals.append(path(fixed_series(q)(s[0],s[-1]+1),s[0],s[-1]+1)['sr']*np.sqrt(3024))
            print('OU',days,th,'entries',trips,'annualized for each year',np.round(vals,2))


if __name__=='__main__':
    calendar()
    contamination()
    concentration()
    ou_checks()
