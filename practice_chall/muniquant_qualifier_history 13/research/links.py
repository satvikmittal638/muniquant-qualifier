"""Independent check of the fourth note. Separate supplied conventions and
executable replays. No new rules are introduced into the live bot here.
"""
from data13 import *
from overlay import base_positions
from scipy.stats import ttest_ind

def prior(n):
    return pd.Series(Y).shift().rolling(n).sum().values

def vol(n):
    return pd.Series(Y).shift().rolling(n).std().values

def mt(n=3,k=.75,v=20,mask=3):
    x=prior(n)
    return np.where(abs(x)>k*vol(v)*np.sqrt(n),-np.sign(x),0).astype(int)*((mask>>W)&1)

def trim(p,trend):
    return p-((trend>0)&(p>0))

triple=(U.iloc[:,:3].values>=.6).all(axis=1)
clean=np.where(triple,0,P)
A=trim(clean,prior(3))
M=mt()
C=A+M
sma=H.close.rolling(12).mean()/H.close.rolling(48).mean()-1
cross=sma.shift().iloc[::12].values*1e4
curves={'base':P,'clean':clean,'A':A,'A two':A.clip(-2),'M':M,'C':C,
        'base + M':P+M,'A no triple filter':trim(P,prior(3)),
        'A 2d':trim(clean,prior(2)),'A 5d':trim(clean,prior(5)),
        'A xover':trim(clean,cross),
        'M xover':np.where(abs(cross)>.5*vol(20),-np.sign(cross),0)*(W<2),
        'M long':M.clip(0),'M short':M.clip(max=0),'Mon':M*(W==0),'Tue':M*(W==1)}

def ref(p,i,j):
    # The proposed study's convention grants a fill at the first open.
    lots=np.repeat(p[i:j],12)
    op=H.open.values[12*i:12*j]
    cl=H.close.values[12*i:12*j]
    gain=25*(lots*(cl-op)-np.abs(np.diff(lots,prepend=0))*op*.00025)
    gain[-1]-=25*.00025*abs(lots[-1])*cl[-1]
    path=gain/(1e6+np.cumsum(gain)-gain)
    return path.mean()/path.std() if path.std() else 0.

def check():
    cases=[(str(i+1),lo,lo+170) for i,lo in enumerate(FOLDS)]
    cases.extend([('full 2025',1048,1309),('Q2 to Q4',1112,1309),('Apr 9 to Dec',1118,1309),
                  ('2026',1309,len(D)),('Apr 9 onward',1118,len(D)),('2025 onward',1048,len(D)),
                  ('last 340',1226,len(D))])
    rows=[]
    for period,i,j in cases:
        for label,q in curves.items():
            p=q[i:j]
            assert abs(np.diff(p,prepend=0)).max()<=5
            rows.append(dict(period=period,rule=label,first_open_sr=ref(q,i,j),
                             delayed=metrics(p,i,delay=1)['hourly_sr'],**metrics(p,i)))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'links.csv',index=False)
    table=df.pivot(index='period',columns='rule',values='hourly_sr')
    print(table[['base','clean','A','M','C','base + M','A no triple filter']].round(4))
    print('Lookbacks',table.loc[['Apr 9 to Dec','2026'],['base','clean','A','A 2d','A 5d','A xover']].round(4))
    # Compare with the detector active. Preserve the bot's original decisions
    # during detected historical Tuesday states.
    rows=[]
    for i in FOLDS:
        bot,old=base_positions(i)
        for name in ('base','A','base + M','C'):
            raw=curves[name][i:i+170]
            p=np.where(old,bot,raw)
            assert abs(np.diff(p,prepend=0)).max()<=5
            rows.append(dict(start=i,rule=name,**metrics(p,i)))
    d=pd.DataFrame(rows)
    print(d.pivot(index='start',columns='rule',values='hourly_sr').round(4))
    d.to_csv(OUT/'links_detector.csv',index=False)
    rows=[]
    for i in range(1118,1397):
        for label in ['base','clean','A','C','base + M','A two']:
            q=curves[label]
            rows.append(dict(start=i,rule=label,first_open_sr=ref(q,i,i+170),
                             **metrics(q[i:i+170],i)))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'links_rolling.csv',index=False)
    for step,key in [(2,'first_open_sr'),(2,'hourly_sr'),(1,'hourly_sr')]:
        a=d.pivot(index='start',columns='rule',values=key).iloc[::step]
        print(len(a),key,(a.sub(a.base,axis=0)>0).sum().to_dict())
        print(a[['base','C']].quantile([0,.5,1]).round(5))
        if step==2 and key=='first_open_sr':assert (a.C>a.base).sum()==136

def diagnostics():
    # Volatility strata and additional claims about overnight vs intraday effects.
    rv=vol(20)*np.sqrt(252)/100
    rows=[]
    for label,i,j in [('early',5,1048),('2025 onward',1048,1566),('April 9 onward',1118,1566)]:
        sample=(D.index>=i)&(D.index<j)&(W>=2)
        for volname,subset in [('low',rv<18),('high',rv>=24)]:
            m=sample&subset
            rows.append(dict(period=label,volatility=volname,n=m.sum(),corr=np.corrcoef(Y[m],S[m])[0,1]))
    pd.DataFrame(rows).to_csv(OUT/'links_vol.csv',index=False)
    # Test first-bar news disappointment using a single signed strength sum.
    non=N[(N.category!='ENERGY_COSTS')&(N.tradable_from_bar.dt.hour==8)]
    signed=non.groupby('when').signed.sum().reindex(D.index,fill_value=0).to_numpy()
    rows=[]
    for yr in range(2021,2027):
        for scope,keep in [('except_Tue',W!=1),('Wed_Fri',W>=2)]:
            x=(D.date.dt.year==yr)&keep
            rest=Y-R[:,0]
            m=x&(signed>0)&(R[:,0]<0)
            rows.append(dict(year=yr,scope=scope,n=m.sum(),mean=rest[m].mean(),excess=rest[m].mean()-rest[x].mean()))
    pd.DataFrame(rows).to_csv(OUT/'links_rejection.csv',index=False)

def splits():
    rows=[]
    for name,i,j in [('early',1,1048),('full 2025',1048,1309),('Q2 to Q4',1112,1309),
                     ('Apr 9 to Dec',1118,1309),('2026',1309,1566),('Apr 9 onward',1118,1566)]:
        sample=(D.index>=i)&(D.index<j)&(W>=2)
        morning=R[:,:5].sum(1)
        after=Y-morning
        for label,signal in [('long',S>0),('short',S<0),('long clean',clean>0),('no signal',S==0)]:
            mask=sample&signal
            for how,group,ret in [('prior dip',prior(3)<=0,Y),('adverse morning',morning*(-1 if label=='short' else 1)<0,after)]:
                a,b=ret[mask&group],ret[mask&~group]
                if min(len(a),len(b))<2:continue
                stat=ttest_ind(a,b,equal_var=False)
                rows.append(dict(period=name,group=label,split=how,n_yes=len(a),n_no=len(b),
                                 mean_yes=a.mean(),mean_no=b.mean(),gap=a.mean()-b.mean(),p=stat.pvalue))
    d=pd.DataFrame(rows)
    print(d[d.period=='Apr 9 onward'].round(4).to_string(index=False))
    d.to_csv(OUT/'links_splits.csv',index=False)
    for i,j in [(1048,1309),(1118,1309),(1309,1566)]:
        a=prior(3)[i:j]; y=Y[i:j]; z=vol(20)[i:j]
        for w in range(5):
            m=(W[i:j]==w)
            print(i,w,'M counts',sum(m&(a<-.75*z*np.sqrt(3))),sum(m&(a>.75*z*np.sqrt(3))))
    # Check if the price effect is distinguishable from general mean reversion.
    rows=[]
    for name,i in [('whole',36),('2025 onward',1048),('Apr 9 onward',1118),('2026',1309)]:
        m=(D.index>=i)&(W>=2)
        dip=(prior(3)<=0).astype(int)
        z=np.column_stack([np.ones(len(Y)),W==3,W==4,S==-1,S==1,S==2,dip,
                           (S>0)*dip,(S<0)*dip])[m].astype(float)
        a=np.linalg.inv(z.T@z)
        b=a@z.T@Y[m]
        err=Y[m]-z@b
        g=pd.DataFrame(z*err[:,None]).groupby((D.index[m]-1)//5).sum().values
        se=np.sqrt(np.diag(a@(g.T@g)@a)*len(g)/(len(g)-1)*(len(z)-1)/(len(z)-len(b)))
        for k,term in enumerate(['intercept','Thu','Fri','negative','positive','double','dip','dip:long','dip:short']):
            rows.append(dict(period=name,term=term,bps=b[k],se=se[k],t=b[k]/se[k]))
    df=pd.DataFrame(rows)
    print(df[df.term=='dip:long'].round(3))
    df.to_csv(OUT/'links_interactions.csv',index=False)

def pairs():
    rng=np.random.default_rng(407)
    rows=[]
    for start in [1118,1048,1226,1396]:
        for block in [1,5,20,40]:
            n=len(Y)-start
            ix=(rng.integers(n,size=(10000,(n+block-1)//block,1))+np.arange(block))%n
            ix=ix.reshape(len(ix),-1)[:,:n]
            for name in ['base','A','C','base + M','A no triple filter','clean']:
                p=curves[name]
                lots=np.repeat(p[start:],12)
                lots[0]=0
                op=H.open.values[12*start:]
                cl=H.close.values[12*start:]
                flow=25*(lots*(cl-op)-.00025*abs(np.diff(lots,prepend=0))*op)
                flow[-1]-=.00025*25*abs(lots[-1])*cl[-1]
                a=(flow/(1e6+flow.cumsum()-flow)).reshape(-1,12)
                mu=a.mean(1)[ix].mean(1)
                sr=mu/np.sqrt((a*a).mean(1)[ix].mean(1)-mu*mu)
                if name=='base':
                    base=sr
                    continue
                low,med,high=np.quantile(sr-base,[.025,.5,.975])
                rows.append(dict(start=start,block=block,rule=name,low=low,median=med,high=high,
                                 better=(sr>base).mean()))
    d=pd.DataFrame(rows)
    print(d.query('rule=="C"').round(4).to_string(index=False))
    d.to_csv(OUT/'links_pairs.csv',index=False)

if __name__=='__main__':
    check()
    diagnostics()
    splits()
    pairs()
