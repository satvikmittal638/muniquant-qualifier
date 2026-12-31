"""Challenge 11. Conditional MACRO study and full account replay."""
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind,ttest_1samp
from deep_check import macro,CORE,Y,N,BREAK,TEST,DATES,HERE,COST,strengths,VW
from transitions import trade,event,day

options={'core':{},'quarter':dict(rule='day',weight=.25),'one':dict(rule='day',round_mode='one'),
         'half':dict(rule='day',weight=.5),'quarter immediate':dict(rule='day',weight=.25,clip=40),
         'quarter rounded':dict(rule='day',weight=.25,round_mode='lots'),
         'large core':dict(allocation=.5,cap=.9,max_lots=15,clip=40),
         'large quarter':dict(rule='day',weight=.25,allocation=.5,cap=.9,max_lots=15,clip=40),
         'large core staged':dict(allocation=.5,cap=.9,max_lots=15),
         'large quarter staged':dict(rule='day',weight=.25,allocation=.5,cap=.9,max_lots=15)}
periods={'early':(0,BREAK),'recent':(BREAK,N),'2025':(1048,1309),'2026':(1309,N),
         'first170':(1056,1226),'middle170':(1226,TEST),'last170':(TEST,N)}
def sr(x):
    return x.mean()/x.std(ddof=1)

def describe():
    for label,(lo,hi) in periods.items():
        s=(day>=lo)&(day<hi)
        print(label)
        for on in [False,True]:
            valid=(CORE==on)&s
            a=Y[valid&macro]
            b=Y[valid&~macro]
            print('P',int(on),'n+, n-, mean+, mean-, diff, Welch p, p vs 0, top3 removed',
                  np.round([len(a),len(b),a.mean(),b.mean(),a.mean()-b.mean(),ttest_ind(a,b,equal_var=False).pvalue,
                            ttest_1samp(a,0).pvalue,np.sort(a)[:-3].mean()],5))
        # Common five-day block sandwich SE for the interaction and two conditional differences.
        x=np.column_stack([np.ones(N),CORE,macro,CORE&macro])[s]
        inv=np.linalg.inv(x.T@x)
        beta=inv@x.T@Y[s]
        scores=x*(Y[s]-x@beta)[:,None]
        totals=np.add.reduceat(scores,np.arange(0,len(x),5),axis=0)
        se=np.sqrt((inv@totals.T@totals@inv).diagonal())
        print('interaction, cluster SE',beta[-1].round(2),se[-1].round(2))
    # Test if prior-day rebound drives the macro results.
    s=(day>=BREAK)&~CORE&~event
    print('omit rebound days',sum(s&macro),Y[s&macro].mean(),Y[s&~macro].mean(),ttest_ind(Y[s&macro],Y[s&~macro],equal_var=False))

def searches():
    # Only news buckets known by 08:00. Score the conditional comparison on idle days
    # and the change in that comparison on production days. Mechanically omit the
    # underlying PRODUCTION positive pre_open bucket.
    cols=[k for k in strengths if not k.endswith('intraday') and k!='PRODUCTION positive pre_open']
    idx=cols.index('MACRO negative pre_open')
    sel=np.arange(BREAK,N)
    x=(strengths[cols].to_numpy()[sel]>0).astype(float)
    contributions=[]
    for condition in [~CORE[sel],CORE[sel]]:
        g=x[condition]
        w=g-g.mean(0)
        resid=Y[sel][condition]-Y[sel][condition].mean()
        score=np.zeros_like(x)
        score[condition]=w*resid[:,None]/np.maximum(1.e-9,(w*w).sum(0))
        contributions.append(score)
    valid=np.min([((x[mask]).sum(0)) for mask in [CORE[sel],~CORE[sel]]],axis=0)>=5
    valid&=np.min([((1-x[mask]).sum(0)) for mask in [CORE[sel],~CORE[sel]]],axis=0)>=5
    mat=np.column_stack([contributions[0],(contributions[1]-contributions[0])[:,valid]])
    labels=['idle '+k for k in cols]+['interaction '+k for k in np.array(cols)[valid]]
    j=labels.index('interaction '+cols[idx])
    rng=np.random.default_rng(921)
    for width in [1,5,10]:
        m=np.add.reduceat(mat,np.arange(0,len(mat),width),axis=0)
        m=m/np.linalg.norm(m,axis=0)
        obs=abs(m.sum(0))
        samples=np.abs(rng.choice([-1.,1.],size=(9999,len(m)))@m)
        p=(1+(samples>=obs).sum(0))/10000
        adj=(1+(samples.max(1)[:,None]>=obs).sum(0))/10000
        print('block',width,'family',len(labels),'min corrected',min(adj),'macro idle/interaction raw',p[[idx,j]],'adjusted',adj[[idx,j]])
        if width==5:
            pd.DataFrame(dict(name=labels,abs_score=obs,p=p,p_max=adj)).sort_values('p').to_csv(HERE/'macro_family.csv',index=False)

def compare():
    n=N-BREAK
    rows=[]
    rng=np.random.default_rng(415)
    idx=(rng.integers(n,size=(5000,53,1))+np.arange(10)).reshape(5000,-1)[:,:n]%n
    for label,args in options.items():
        row={'name':label}
        for period,(lo,hi) in periods.items():
            p,m=trade(lo,hi,forced=macro,**args)
            row[period]=m['sr']
            if period=='recent':
                row.update(net=m['net'],actions=m['orders'],fees=m['fees'])
                mu=p.mean(1)[idx].mean(1)
                sd=np.sqrt(((p**2).mean(1)[idx].mean(1)-mu**2)*n*12/(n*12-1))
                if label=='core':
                    base=mu/sd
                    base_hours=p
                row['ci_lo'],row['ci_hi']=np.quantile(mu/sd-base,[.025,.975])
                if label=='quarter':
                    q=DATES.iloc[BREAK:].dt.to_period('Q').to_numpy()
                    for qt in np.unique(q)[1:]:
                        keep=q!=qt
                        print('omit',qt,'change',round(sr(p[keep])-sr(base_hours[keep]),5))
        for key,extra in [('delay',dict(delay=1)),('double',dict(fee=2*COST))]:
            for start,tag in [(BREAK,'recent'),(TEST,'last')]:
                row[tag+'_'+key]=trade(start,N,forced=macro,**args,**extra)[1]['sr']
        rows.append(row)
    tbl=pd.DataFrame(rows)
    print(tbl.round(5).to_string(index=False))
    tbl.to_csv(HERE/'macro_replays.csv',index=False)
    for label in ['core','quarter','large core','large quarter']:
        rolling=np.array([trade(lo,lo+170,forced=macro,**options[label])[1]['sr'] for lo in range(BREAK,N-169)])
        if label in ['core','large core']:
            ref=rolling
        print('rolling',label,'min,median,max,improvements',np.round([min(rolling),np.median(rolling),max(rolling),sum(rolling>ref)],5))
    # Event isolation. No resizing of the core from accumulated overlay profits.
    budgets={}
    b=trade(BREAK,N,sizing=budgets)[1]
    for avoid in [False,True]:
        flags=macro&~event if avoid else macro
        m=trade(BREAK,N,forced=flags,sizing=budgets,**options['quarter'])[1]
        print('frozen budget, skip rebounds',avoid,'SR, incremental USD',m['sr'],(m['net']-b['net'])*1e6)

def matched():
    # Under the null, randomly reassign MACRO among idle dates in the same calendar month,
    # preserving count and actual core dates. Replay the entire trading rule at each draw.
    dates=np.arange(BREAK,N)
    eligible=dates[~CORE[dates]]
    month=DATES.dt.to_period('M').to_numpy()
    rng=np.random.default_rng(5832)
    actual=trade(BREAK,N,forced=macro,**options['quarter'])[1]['sr']
    base=trade(BREAK,N)[1]['sr']
    out=[]
    for split in [False,True]:
        groups=month[eligible].astype(str)
        if split:
            high=VW[eligible]>pd.Series(VW[eligible]).groupby(groups).transform('median').to_numpy()
            groups=np.char.add(groups.astype(str),np.where(high,'H','L'))
        draws=1999
        random=np.zeros((draws,N),dtype=bool)
        for key in np.unique(groups):
            g=eligible[groups==key]
            k=sum(macro[g])
            if k:
                selected=rng.permuted(np.broadcast_to(g,(draws,len(g))),axis=1)[:,:k]
                random[np.arange(draws)[:,None],selected]=True
        null=np.array([trade(BREAK,N,forced=m.tolist(),**options['quarter'])[1]['sr'] for m in random])
        print('matched by volatility',split,'actual, null mean, delta q025/50/975, one-sided p, harm rate',
              np.round([actual,null.mean(),*np.quantile(null-base,[.025,.5,.975]),(1+sum(null>=actual))/(draws+1),np.mean(null<base)],5))
        out.append(null)
    pd.DataFrame({'month':out[0],'month_vol':out[1]}).to_csv(HERE/'macro_placebos.csv',index=False)
if __name__=='__main__':
    describe()
    searches()
    compare()
    matched()
