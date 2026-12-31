"""Controls and randomization for the five submitted hypotheses."""
from followup import *
from scipy.stats import norm

def tilt(m):
    return np.where(core*m<0,core,blend(m))

def group_results(y, cols, blocks):
    X=np.column_stack((np.ones(len(y)),*cols.values()))
    bf=np.linalg.pinv(X.T@X)
    b=bf@X.T@y
    res=y-X@b
    g,ix=np.unique(blocks,return_inverse=True)
    score=np.zeros((len(g),len(b)))
    np.add.at(score,ix,res[:,None]*X)
    cov=bf@score.T@score@bf*len(g)/(len(g)-1)*(len(y)-1)/(len(y)-len(b))
    se=np.sqrt(np.maximum(np.diag(cov),0))
    t=b/np.maximum(se,1e-12)
    return pd.DataFrame({'term':['const',*cols.keys()],'coef':b,'se':se,'t':t,
                         'p':2*student.sf(abs(t),len(g)-1),'blocks':len(g),'n':len(y)})

def controls():
    results=[]
    def record(tag,era_,y,cols,ids,dates):
        df=group_results(y[ids],{k:v[ids] for k,v in cols.items()},dates[ids]//15)
        df['group']=tag
        df['era']=era_
        results.append(df)
    for label,b in [('pre',T<split),('post',T>=split),('all',T>=0)]:
        wd_ind={f'w{j}':(W==j).astype(float) for j in range(1,5)}
        record('Policy',label,D,{**wd_ind,'all-days':Q*1.,'extra-Wed-Fri':Q*eligible*1.},b,T)
        record('Thu',label,D,{'Wed move':prev,'Wed event':lag(Q),'Thu event':Q},b&(W==3),T)
        record('ThuX',label,D,{'Wed move':prev,'Wed event':lag(Q),'Thu event':Q,
                                 'Wed x Thu event':prev*Q},b&(W==3),T)
        for days,name in [(b&(W==3)&Q,'Thu event'),(b&(W==3)&~Q,'Thu ordinary')]:
            record(name,label,D,{'Wed move':prev,'Wed event':lag(Q)},days,T)
        record('Anchor',label,D,{**wd_ind,'log distance':np.log(P/2600)*100,
            'Event':eligible*Q,'Wed move x Thu':prev*(W==3),'prior 24':daily_move(2)},b,T)
        # Overlapping six-return observations are clustered, never treated as iid.
        x,y,z=past(6),fwd(6),past(24)
        valid=b[day]&np.isfinite(x+y+z)&(H+6<=len(h))&((day+((step+5)//12)<split) if label=='pre' else True)
        wd_cols={f'w{j}':(wd==j)*1. for j in range(1,5)}
        hr_cols={f'hr{j}':(step==j)*1. for j in range(1,12)}
        nuisance={**wd_cols,**hr_cols,'Policy':(eligible*Q)[day]*1.,'Thu x Wed':(prev*(W==3))[day],
                  'Anchor':np.log(ap/2600)*100,'prior volatility':v5[day]}
        for tag,cols in [('Unconditional',{}),('Adjusted',nuisance),('Residual',
                     {**nuisance,'Existing lots':core,'Old model':old[day]*(day<split)})]:
            if label=='post' and 'Old model' in cols:
                cols.pop('Old model')
            record(tag,label,y,{**cols,'Macro':macro*1.,'6 hours':x,'24 hours':z,'6h x Macro':x*macro},valid,T[day])
        record('24 outside',label,y,{'6 hours':x,'24 hours':z},valid&~macro&(wd!=3),T[day])
    df=pd.concat(results,ignore_index=True)
    df.to_csv(OUT/'controlled.csv',index=False)
    print(df[df.term.isin(['all-days','extra-Wed-Fri','Wed move','Wed x Thu event','log distance','6h x Macro','24 hours','6 hours'])].round(4).to_string(index=False))

def daily_move(k):
    return (P/lag(P,k,P[0])-1)*1e4

def splitsets():
    return {'all':(0,N),'early':(0,split),'late':(split,N),'recent':(N-170,N)}

def paired(qs,reps=10000,basename='paired'):
    rec=[]
    for era_,(l,u) in splitsets().items():
        # Complete-week resamples, omitting partial weeks at the two ends.
        l+=(-l)%5
        u-=u%5
        for block in [1,4,8]:
            sim=bootstrap({k:q.reshape(-1,12) for k,q in qs.items()},lo=l,hi=u,block=block,reps=reps)
            for name in qs:
                if name=='Live': continue
                x=sim[name]-sim['Live']
                rec.append([name,era_,block,*np.quantile(x,[.025,.5,.975]),(x>0).mean()])
    df=pd.DataFrame(rec,columns=['name','era','block','lo','median','hi','better'])
    print(df[(df.block==4)&(df.era!='recent')].round(3).to_string(index=False))
    df.to_csv(OUT/(basename+'.csv'),index=False)

def shuffle_macro(reps=1999,same_day=False):
    # Move the entire daily news schedule to another matching weekday within
    # 8-week calendar chunks. This keeps counts, clustering and typical hours.
    rng=np.random.default_rng(42700)
    source=np.tile(T,(reps,1))
    for days in [T[T<split],T[T>=split]]:
        for chunk in np.unique(days//40):
            for w in range(5):
                a=days[(days//40==chunk)&(days%5==w)]
                if len(a)>1:
                    source[:,a]=a[rng.random((reps,len(a))).argsort(axis=1)]
    event_rows=macro.reshape(N,12)
    out=[]
    side=np.sign(past(6))
    isbig=abs(past(6))>=v5[day]*np.sqrt(6)
    for row,ix in enumerate(np.vstack([T,source])):
        e=event_rows[ix].ravel()
        m=pulse(e&isbig,side,6,same_day)
        for label,v in [('overlay',blend(m)),('agree',tilt(m)),('flat',np.where(core==0,m,core))]:
            r=paths(v)[0]
            out.append([row,label,sr(r),sr(r[pre]),sr(r[post])])
    df=pd.DataFrame(out,columns=['shuffle','name','all','pre','post'])
    df.to_csv(OUT/('v2_placebo.csv' if same_day else 'macro_placebo.csv'),index=False)
    for name,g in df.groupby('name'):
        for label in ['all','pre','post']:
            x=g[label].to_numpy()
            print(name,label,'actual',round(x[0],3),'shuffled percentiles',np.quantile(x[1:],[.025,.5,.975]).round(3),
                  'p',round((x>=x[0]).mean(),4))

def weekday_test(reps=4999):
    # Remove the common event coefficient under the null and randomize
    # restricted residuals with one sign per three weeks. Test all 10 triplets.
    from itertools import combinations
    rng=np.random.default_rng(6479)
    keys=np.column_stack([np.ones(N),Q,*[W==w for w in range(1,5)]])
    res=D-keys@np.linalg.lstsq(keys,D,rcond=None)[0]
    signs=rng.choice([-1,1],(reps+1,87))
    signs[0]=1
    tab=[]
    for group in combinations(range(5),3):
        extra=np.isin(W,group)*Q*1.
        x=extra-keys@np.linalg.lstsq(keys,extra,rcond=None)[0]
        block=(x*res).reshape(-1,15).sum(1)
        z=signs@block/np.linalg.norm(block)
        tab.append((group,x@D/(x@x),z))
    mx=abs(np.array([v[2] for v in tab])).max(0)
    for group,b,z in tab:
        print('Weekday subset',group,'extra effect',round(b,2),'raw',round((abs(z)>=abs(z[0])).mean(),4),
              'max p',round((mx>=abs(z[0])).mean(),4))

def macro_grid(same_day=False):
    rows=[]
    for k,j,cut in product([3,5,6,7,9,12],[3,4,5,6,7,8,9,12],[0,.5,.75,1,1.25,1.5,2]):
        m=mtrade(k,j,cut,same_day=same_day)
        for mode,q in [('overlay',blend(m)),('agree',tilt(m)),('flat',np.where(core==0,m,core))]:
            out=[]
            for label,(l,u) in splitsets().items():
                out.append(sr(paths(q,l,u)[0])-sr(paths(core,l,u)[0]))
            rows.append([mode,k,j,cut,*out])
    df=pd.DataFrame(rows,columns=['mode','look','hold','cut',*splitsets().keys()])
    df.to_csv(OUT/('v2_grid.csv' if same_day else 'macro_grid.csv'),index=False)
    local=df.query('5<=look<=7 and 5<=hold<=7 and .75<=cut<=1.25')
    for label,v in [('neighborhood',local),('wide',df)]:
        print(label,v.groupby('mode')[['all','early','late','recent']].agg(['min','median','max']).round(3).to_string())
        print(label,'share ahead in both halves',((v.early>0)&(v.late>0)).groupby(v['mode']).mean())

if __name__=='__main__':
    controls()
    weekday_test()
    m=mtrade()
    qs={'Live':core,'overlay':blend(m),'agree':tilt(m),'flat':np.where(core==0,m,core),
        'add 24h':signals()['Add 24h'],'add Thu':signals()['Add Thu'],'add anchor':signals()['Add anchor']}
    paired(qs)
    macro_grid()
    shuffle_macro()
