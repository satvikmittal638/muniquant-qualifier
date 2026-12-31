"""Compare publication-time claims with direct measurements, excluding untradable rows."""
from audit import *
from scipy.stats import ttest_ind
from execution import replay
from robustness import bootstrap

def zscore(vals):
    v=np.asarray(vals)
    v=v[np.isfinite(v)]
    return v.mean()*np.sqrt(len(v))/v.std(ddof=1) if len(v)>1 and v.std()>0 else np.nan

def news_checks():
    print('unique headlines',n.headline.nunique(),'news outside history',len(n)-len(news))
    print('max adjacent gap',abs(op[1:]-cl[:-1]).max())
    print(news.groupby(['category','window']).positive.agg(['size','mean']).round(3).to_string())
    hourly=R.ravel()
    def fwd(frame,k):
        z=pd.Series(hourly).rolling(k).sum().shift(1-k)
        return z.iloc[frame.bar].to_numpy()
    pos=news[(news.category=='ANALYST_RESEARCH')&news.positive&(news.window=='intraday')].copy()
    for k in [1,4,12]:
        pos[k]=fwd(pos,k)
        print('positive research',k,len(pos),np.nanmean(pos[k]),zscore(pos[k]),pos.strength.corr(pos[k]))
    print(pos.groupby('pub').agg({1:['size','mean'],4:['mean',zscore]}).round(2))
    print('Four bars by year',pos.groupby(pos.timestamp.dt.year)[4].mean().round(2))
    for w,k in [('intraday',1),('pre_open',4)]:
        frame=news[(news.category=='ANALYST_RESEARCH')&(~news.positive)&(news.window==w)&(y[news.day]>=2025)]
        ret=fwd(frame,k)
        print('negative research recent',w,len(ret),round(ret.mean(),2),round(zscore(ret),2))
    for m in [alltime,rec,post]:
        print('Period days',m.sum())
        for category in [True,False]:
            rows=news[(news.category=='MACRO')&(news.window=='after_close')&(news.positive==category)&m[news.day]]
            print('macro',category,len(rows),'headlines /',rows.day.nunique(),'days',round(fwd(rows,12).mean(),2))
        print('macro day excess',D[m&macro].mean()-D[m&~macro].mean())
        print('Analyst by EMA sign', [R[ar&m&(ema(12,26)[6::12]==s),6:8].sum(1).mean() for s in [-1,1]])
        print('16:00 return difference late vs early',ttest_ind(R[m&late,8],R[m&ar&~late,8],equal_var=False))
    print('annual morning-afternoon correlation / daily std')
    for year in range(2022,2027):
        print(year,[(round(np.corrcoef(R[ix,:6].sum(1),R[ix,6:].sum(1))[0,1],3),round(D[ix].std(),1))
                    for k in range(5) for ix in [(y==year)&(days.weekday==k)]])
        print('3 old rules daily bp',np.round([D[(y==year)&m].mean() for m in [demand,~inv,~geo]],1))
    print('late only vs all rolling 170 day counts')
    for g in [late,ar]:
        print(pd.Series(g[alltime]).rolling(170).sum().agg(['min','max']))

def extras():
    # Compare explicit calendar claims with day-level observations.
    nextday=days+pd.offsets.BDay(1)
    lastday=days.month!=nextday.month
    turn=(days.day<=3)|lastday
    for label,g in [('turn',turn),('third Wed',(days.weekday==2)&(days.day>=15)&(days.day<=21)),
                    ('third Fri',(days.weekday==4)&(days.day>=15)&(days.day<=21)),
                    ('quarter end',lastday&(days.month%3==0))]:
        print(label,[round(zscore(D[m&g]),2) for m in [alltime,pre,post]])
    for group in [hour,h.index.weekday,h.index.month,h.index.day,h.index.weekday*24+hour]:
        print('Max abs calendar t',round(pd.Series(R.ravel()).groupby(group).apply(zscore).abs().max(),2))
    # Use end-of-day news only from previous completed tradable days.
    for k in [3,5,10]:
        values={}
        for cat in sorted(news.category.unique()):
            sub=news[news.category==cat]
            for strength in [False,True]:
                weights=2*sub.positive.astype(int)-1
                if strength: weights=weights*sub.strength
                signal=pd.Series(np.bincount(sub.day,weights=weights,minlength=N)).rolling(k).sum().shift().to_numpy()
                values[cat+str(strength)]=[zscore((D*signal)[m]) for m in [pre,post]]
        print(k,'max same-sign min |t|',max(min(abs(a),abs(b)) for a,b in values.values() if a*b>0))

def sensitivity():
    v2=base+slot(2*late,16,17)
    for m in [alltime,post]:
        print('Period',sum(m),'days')
        for k in range(5):
            v=base+slot(k*late,16,17)
            print(k,'lots', [round(replay(v,m,c,l)['sharpe'],3) for c,l in [(2.5,0),(5,0),(2.5,1)]])
        print('Increment excluding 3 best',round(sum(sorted((account(v2)-account(base)).reshape(-1,12).sum(1)[m])[:-3]),2))
        for k in [5,10,20,40]:
            print('Joint bootstrap',k,bootstrap({'original':base,'partial':v2,'full':extended},m,k).round(3).to_string())
    print('Year and period replays')
    rows=[]
    for label,m in zip(labels,blocks):
        for name,p in [('original',base),('partial',v2),('full',extended),('macro+partial',v2+mac),
                       ('RSI+partial',v2+momentum()),('EMA+partial',v2+ema(16,48))]:
            rows.append({'period':label,'strategy':name,**replay(p,m)})
    results=pd.DataFrame(rows)
    print(results.pivot(index='period',columns='strategy',values='sharpe').round(2).to_string())
    results.to_csv(ROOT/'period_results.csv',index=False,float_format='%.5f')

if __name__=='__main__':
    news_checks()
    extras()
    sensitivity()
