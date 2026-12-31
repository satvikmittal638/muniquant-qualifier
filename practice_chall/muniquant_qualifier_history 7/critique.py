"""Check the independent critique. All historical tests use this folder only."""
from audit import *
from execution import replay
from scipy.stats import ttest_ind,ttest_rel,pearsonr,chisquare,f_oneway

current=base+slot(2*late,16,17)
e=ema(16,48)
pub=np.zeros(N,int)
for k in range(10,14):
    mask=event('ANALYST_RESEARCH','intraday',True,k,k)
    assert not pub[mask].any()
    pub[mask]=k
assert np.all((pub!=0)==ar)
def scaled(tier=.40,retain=.50,drop10=False,change12=False):
    v=slot(1.0*late,14,16)+slot(retain*late,16,17)
    for k in [10,11,12]:
        if k==10 and drop10: continue
        start=13 if (k==12 and change12) else 14
        v+=slot(tier*(pub==k),start,start+2)
    return v
configs={'A':slot(ar,14,16),'B':scaled(retain=0),'C':scaled(),
         'D':scaled(.45,drop10=True),'E':scaled(.45,drop10=True,change12=True)}
def exposure_tests():
    for m in [alltime,post]:
        idx=np.repeat(m,12)
        print('Active share',m.sum(),np.mean(current[idx]!=0))
        for pos in [current,e,current+e]:
            p=account(pos)[idx]
            r=p/(1e6+p.cumsum()-p)
            print('std in bp, annualized SR',np.round([r.std()*1e4,sr(r)],3))
        print('independent risk weights',np.corrcoef(account(current)[idx],account(e)[idx])[0,1])
    g={**configs,**{f'blend{w}':(1-w)*configs['C']+w*e for w in [.05,.08,.12,.25]},
       **{f'plus{w}':(configs['C']+w*e).clip(-1,1) for w in [.05,.08,.12,.25]}}
    rows={}
    for name,v in g.items():
        a=replay(v,fraction=True,clip=False)
        rows[name]=[a['ret'],a['sharpe'],*[replay(v,m,fraction=True,clip=False)['sharpe'] for m in blocks[3:]],
                    replay(v,post,cost=5,fraction=True,clip=False)['sharpe']]
    print(pd.DataFrame.from_dict(rows,orient='index',columns=['return','all',*labels[3:],'post2x']).round(2).to_string())
    print('Fixed lots vs ideal continuous weights, with transaction netting')
    for k in [0,.125,.25,.375,.5,.75,1]:
        print(k,sharpes(current+k*e)[[0,1,3,4]].round(3))

def timing():
    print('counts',np.bincount(pub)[10:],chisquare(np.bincount(pub)[10:]))
    minute=news[(news.category=='ANALYST_RESEARCH')&news.positive&news.pub.between(10,13)].timestamp
    minutes=14*60-(minute.dt.hour*60+minute.dt.minute).to_numpy()
    print('Early time slope',pearsonr(minutes[~late[ar]],R[ar&~late,6:8].sum(1)))
    def r2(X,end):
        target=R[ar,6:end].sum(1)
        return 1-np.var(target-X@np.linalg.lstsq(X,target,rcond=None)[0])/np.var(target)
    Z=np.column_stack([np.ones(ar.sum()),late[ar]])
    for end in (8,9):
        print('13 step R2 vs step plus minute',end,r2(Z,end),r2(np.column_stack([Z,minutes]),end))
    for m in [alltime,post]:
        for k in [10,11,12,13]:
            r=R[m&(pub==k)]
            print(m.sum(),k,len(r),'13-16 hourly',r[:,5:9].mean(0).round(2),'shift 1h earlier paired p',
                  ttest_rel(r[:,5],r[:,7]).pvalue)
        print('10 vs 11-12',ttest_ind(R[m&(pub==10),6:8].sum(1),R[m&np.isin(pub,[11,12]),6:8].sum(1),equal_var=False))
    for yr in range(2022,2027):
        r=R[(y==yr)&(pub==12)]
        print('12:xx',yr,len(r),'shift vs original',r[:,5:7].sum(1).mean(),r[:,6:8].sum(1).mean())
    x=D[post]
    print('ANOVA',f_oneway(*[x[i:i+20] for i in range(0,len(x)-19,20)]))
    print('daily autocorrelations',[round(pd.Series(x).autocorr(i),3) for i in range(1,9)])

if __name__=='__main__':
    exposure_tests()
    timing()
