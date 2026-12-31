"""Audit intraday claims in the three notes. Times refer to hourly opens.
For headlines we can enter on tradable_from_bar. A price change needs
another hour to become observable. No hourly volume or spread used to trade.
"""
from data13 import *
from overlay import base_positions
from reversal import position

def news_bar(g,col,op):
    return g.groupby('tradable_from_bar')[col].agg(op).reindex(H.timestamp,fill_value=0).values.reshape(-1,12)

neg=news_bar(N[N.sign<0],'sign','size')
other=N[N.category!='ENERGY_COSTS']
strong=news_bar(other,'strength','max')
dow=np.repeat(W,12)
hour=H.timestamp.dt.hour.to_numpy()
yrs=H.timestamp.dt.year.to_numpy()
r=R.ravel()
early=(yrs>=2021)&(yrs<=2024)
periods={'2021-24':early,'2025':yrs==2025,'2026':yrs==2026}
def bsum(x,width):
    return pd.Series(x.ravel()).rolling(width,min_periods=1).sum().to_numpy()

def forward(x,h):
    return pd.Series(x.ravel()).rolling(h).sum().shift(1-h).to_numpy()

def hold(triggers,length):
    return (bsum(triggers,length)>0).astype(int).reshape(-1,12)

def c(x,y,m):
    m=m&np.isfinite(y)&np.isfinite(x)
    return np.corrcoef(x[m],y[m])[0,1] if m.sum()>3 and x[m].std()>0 else np.nan

def claims():
    x=H.close
    features={'sma12_48':x.rolling(12).mean()/x.rolling(48).mean()-1,
              'dist60':x/x.rolling(60).mean()-1,'ret36':x.pct_change(36),
              'z60':(x-x.rolling(60).mean())/x.rolling(60).std(ddof=0),
              'donch60':(x-x.rolling(60).min())/(x.rolling(60).max()-x.rolling(60).min())}
    rows=[]
    for year in range(2021,2027):
        m=yrs==year
        # Exclude labels that would cross the calendar split.
        for name,k in features.items():
            y=forward(r,24)
            mask=m&np.roll(m,23*-1)
            rows.append(dict(year=year,name=name,corr=c(k.shift().values,y,mask)))
    out=pd.DataFrame(rows)
    print(out.pivot(index='year',columns='name',values='corr').round(3))
    out.to_csv(OUT/'technical_ic.csv',index=False)
    rows=[]
    nb=news_bar(N,'strength','size')
    for label,m in periods.items():
        for name,condition in [('none',nb==0),('any',nb>0),('strong',strong>=.65),
                               ('strong opening',(strong>=.65)&(hour.reshape(-1,12)==8)),
                               ('strong intraday',(strong>=.65)&(hour.reshape(-1,12)>8))]:
            sub=condition.ravel()&m
            for h in [1,3,6,11]:
                mask=sub&np.roll(m,-h)
                y=pd.Series(r).rolling(h).sum().shift(-h).values
                rows.append(dict(period=label,condition=name,h=h,n=sum(mask),corr=c(r,y,mask)))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'continuation.csv',index=False)
    print(df[df.h==6].pivot(index='period',columns='condition',values='corr').round(3))
    rows=[]
    for year in range(2021,2027):
        for half in [1,2]:
            m=(yrs==year)&((H.timestamp.dt.month.to_numpy()>6)==(half==2))
            m=m&np.roll(m,-2)
            def within(x):
                a=pd.Series(x[m])
                return (a-a.groupby(hour[m]).transform('mean')).values
            fwd=forward(r,3)
            z=bsum(neg,3)
            sel=(hour>=9)&(z>=3)&m
            row=dict(period=f'{year}H{half}',negative_corr=np.corrcoef(within(z),within(fwd))[0,1],
                     n=sel.sum(),mean_3h=fwd[sel].mean())
            s=m&(hour==8)&(strong.ravel()>=.65)&np.roll(m,-11)
            row['strong_opens']=s.sum()
            row['corr6']=c(r,pd.Series(r).rolling(6).sum().shift(-6).values,s)
            row['corr11']=c(r,pd.Series(r).rolling(11).sum().shift(-11).values,s)
            rows.append(row)
    df=pd.DataFrame(rows)
    print(df.tail(4).round(4))
    df.to_csv(OUT/'halfyears.csv',index=False)
    for cat,g in N[N.sign<0].groupby('category'):
        q=bsum(news_bar(g,'sign','size'),3)
        print(cat,round(c(q,forward(r,3),yrs==2026),3))
    print('19:00 averages',H.loc[hour==19,['volume_lots','avg_spread_usd']].mean().round(3).values)

def signals():
    # Holding for a burst is capped at one lot even for repeated signals.
    for cut in [2,3,4]:
        hit=(hour>=9)&(bsum(neg,3)>=cut)
        for h in [1,3,6]:
            yield f'negative {cut} hold {h}',hold(hit,h)
    for cut in [.0,.5,.6,.65,.7,.8]:
        for h in [3,6,11]:
            p=np.zeros(R.shape,int)
            p[:,1:h+1]=(np.sign(R[:,0])*(strong[:,0]>=cut))[:,None]
            yield f'open {cut} hold {h}',p
    for tag in ('ap','an','pp','pn'):
        seen=news_bar(other[other.tag==tag],'strength','size')[:,0]>0
        p=np.zeros(R.shape,int)
        p[:,0]=(-1 if tag[1]=='p' else 1)*seen
        yield f'pooled fade {tag}',p
    for cat in ['PHYSICAL_DEMAND','ANALYST_RESEARCH']:
        p=np.zeros(R.shape,int)
        p[:,0]=-(news_bar(other[(other.tag=='ap')&(other.category==cat)],'sign','size')[:,0]>0).astype(int)
        yield f'fade {cat}',p
    for hour_id in range(14,20):
        j=hour_id-8
        p=np.zeros(R.shape,int)
        f=N[(N.category=='SUPPLY_DISRUPTION')&(N.window=='intraday')&(N.tradable_from_bar.dt.hour<=hour_id)]
        v=f.groupby('when').signed.sum().reindex(D.index,fill_value=0).values
        p[:,j:]=-np.sign(v[:,None])
        yield f'supply {hour_id}',p
        side=-np.sign(R[:,:j].sum(1))
        for flag in [False,True]:
            q=p.copy()
            q[:,j:]=(side*((W>=2) if flag else 1))[:,None]
            yield f'fade price {hour_id} late={flag}',q
    yield '3d reversal',np.repeat(position(3,.5,31)[:,None],12,axis=1)
    yield '4d reversal',np.repeat(position(4,.5,3)[:,None],12,axis=1)

def evaluate(universe,filename):
    rows=[]
    bases={i:base_positions(i) for i in FOLDS}
    for name,path in universe:
        for start in FOLDS:
            base,old=bases[start]
            base=np.repeat(base[:,None],12,axis=1)
            p=path[start:start+170].copy().astype(int)
            p[0,0]=0
            combined=np.where(old[:,None],base,np.clip(base+p,-3,2))
            # Constrain any day-to-day changes when switching between policies.
            if np.max(abs(np.diff(combined.ravel())))>5:
                u=combined.ravel()
                for i in range(1,len(u)): u[i]=np.clip(u[i],u[i-1]-5,u[i-1]+5)
            pos=metrics(p,start)
            long=metrics(p.clip(min=0),start)['net_pct']
            short=metrics(p.clip(max=0),start)['net_pct']
            assert np.isclose(long+short,pos['net_pct'])
            combined=metrics(combined,start)
            late=metrics(p,start,delay=1)
            rows.append(dict(name=name,start=start,**pos,long_pct=long,short_pct=short,
                             delay_pct=late['net_pct'],combined_pct=combined['net_pct'],
                             combined_sr=combined['hourly_sr']))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/f'{filename}.csv',index=False)
    return df

if __name__=='__main__':
    claims()
    df=evaluate(signals(),'intraday')
    focus=['supply 18','open 0.65 hold 6','negative 3 hold 3','fade price 16 late=True','pooled fade ap']
    a=df[df.name.isin(focus)]
    print(a.pivot(index='start',columns='name',values='net_pct').round(3).to_string())
    print(a[a.start>=1226].round(4).to_string(index=False))
