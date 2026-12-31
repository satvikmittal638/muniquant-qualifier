"""Challenge 6-only retrospective study. Run from any directory. No network calls."""
import os
import sys
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
import backtest

h = pd.read_csv(ROOT/'prices_hourly.csv')
d = pd.read_csv(ROOT/'prices_daily.csv')
n = pd.read_csv(ROOT/'news.csv')
N = len(d)
T = np.arange(N)
W = T % 5
E = T // 435
wed, late, eligible = W == 2, W >= 3, W >= 2
assert np.array_equal(pd.to_datetime(d.date).dt.weekday, W)
P = d.open.to_numpy()
C = h.close.to_numpy().reshape(-1,12)
O = h.open.to_numpy().reshape(-1,12)
assert np.array_equal(C[:,-1], d.close) and np.array_equal(O[:,0], P)
assert np.array_equal(C.ravel()[:-1],O.ravel()[1:])
R = 10000 * np.log(C/O)
D = 10000*(C[:,-1]/P-1)
first = h.timestamp.searchsorted(n.tradable_from_bar)
assert np.all(h.timestamp.to_numpy()[first[first<len(h)]]==n.tradable_from_bar[first<len(h)].to_numpy())
# Earliest daily open when a message may be included. Intraday messages wait for tomorrow.
n['day'] = (first + 11)//12
n['code'] = n.category.str[:3]+'_'+n.window.str[:2]+'_'+n.sentiment.str[0]
def by_day(agg, col='strength'):
    return n.pivot_table(index='day',columns='code',values=col,aggfunc=agg,fill_value=0).reindex(T,fill_value=0)
strength = by_day('max')
count = by_day('size')
def lag(x,k=1,initial=0):
    a = np.roll(np.asarray(x), k, axis=0)
    a[:k] = initial
    return a
def avg(x,k):
    return pd.Series(x).rolling(k,min_periods=1).mean().to_numpy()
def event(th=.60, delay=1, code='TRA_af_n'):
    return lag(strength[code],delay)>=th
Q = event()
old = np.zeros(N,dtype=int)
for w,code,s in [(0,'MAC_pr_p',1),(1,'SUP_af_n',1),(4,'ANA_pr_p',-1)]:
    j = W==w
    old[j] = np.where(strength[code][j]>0, s, -2*s)
prev = lag(D)
mom2 = P > lag(P,2,np.inf)
rv = np.sqrt(np.mean(R**2,axis=1))
v5 = lag(np.sqrt(avg(rv**2,5)),initial=40)
def bot(q=Q, scale=100, look=2, fri=1, size=True, filt=True):
    short = np.clip(-2+np.floor(prev/scale+.5+1e-10),-3,0) if size else -2
    pos = np.where(W==4,fri,2)
    if filt:
        pos = np.where(P > lag(P,look,np.inf),pos,0)
    return np.where(wed,np.where(q,-3,2),np.where(late,np.where(q,short,pos),0)).astype(int)
base = bot()
simple = np.where(eligible,np.where(Q,-2,1),0)
def bpnl(q,lo=0,hi=N,cost=2.5,delay=0):
    # Every sample begins flat on a Monday and ends flat after Friday.
    a = np.asarray(q)[lo:hi]
    p = np.repeat(a,12) if a.ndim==1 else a.ravel()
    if delay:
        p = lag(p,delay)
    close = C[lo:hi].ravel()
    op = O[lo:hi].ravel()
    p = p.copy()
    p[0] = 0  # no order before the first tick
    assert np.max(abs(np.diff(p,append=0)))<=5
    fees = cost*.0001*25*close*abs(np.diff(p,append=0))
    pnl = 25*p*(close-op)-fees
    eq = 1e6 + pnl.cumsum()
    assert np.all(abs(p)*25*op < np.r_[1e6,eq[:-1]])
    ret = pnl/np.r_[1e6,eq[:-1]]
    return ret,pnl

def sr(r):
    return np.sqrt(2040)*r.mean()/r.std() if r.std() else 0.
def metrics(q,lo=0,hi=N,cost=2.5,delay=0):
    r,pnl = bpnl(q,lo,hi,cost,delay)
    eq = np.r_[1e6,1e6+pnl.cumsum()]
    s = np.sign(q[lo:hi]).ravel()
    return dict(net_pct=pnl.sum()/1e4,sharpe=sr(r),max_dd_pct=100*(1-(eq/np.maximum.accumulate(eq)).min()),
                trades=int(np.sum((s!=0)&(s!=lag(s)))))
def folds():
    return [(115+170*i,285+170*i) for i in range(7)]
def bootstrap(qs,lo=0,hi=N,block=4,reps=10000):
    # Paired circular moving blocks. Resample the same weeks for all candidates.
    rng = np.random.default_rng(67219+block)
    num = (hi-lo)//5
    starts = rng.integers(num,size=(reps,(num+block-1)//block))
    ix = ((starts[:,:,None]+np.arange(block))%num).reshape(reps,-1)[:,:num]
    out = {}
    for name,q in qs.items():
        r,_ = bpnl(q,lo,hi)
        a = r.reshape(-1,60)
        m = a.mean(1)[ix].mean(1)
        m2 = (a*a).mean(1)[ix].mean(1)
        out[name] = np.sqrt(2040)*m/np.sqrt(np.maximum(1e-22,m2-m*m))
    return pd.DataFrame(out)

def match():
    daily,bars,news = backtest.history()
    replay = backtest.Replay(bars,news).run()
    backtest.verify_targets(daily,news,replay.held)
    np.testing.assert_array_equal(np.repeat(base,12),replay.held)
    np.testing.assert_allclose(bpnl(base)[0],replay.returns,atol=1e-12)
    assert metrics(base)['trades']==len(replay.trades)
    for i,j in folds():
        sub = backtest.Replay(bars[i*12:j*12],news).run()
        np.testing.assert_allclose(bpnl(base,i,j)[0],sub.returns,atol=1e-12)
        assert metrics(base,i,j)['trades']==len(sub.trades)
    print('Replay parity verified for all hourly returns and 7 fresh starts.')

def candidates():
    out = {'Running bot':base,'Two-sided core':simple,'Short only':np.where(eligible&Q,-2,0),
           'Long only':np.maximum(base,0),'Bot shorts':np.minimum(base,0),
           'Wednesday only':base*wed,'Thu and Fri only':base*late,
           'No sizing adjustment':bot(size=False),'No momentum gate':bot(filt=False),
           'Neither adjustment':bot(size=False,filt=False),
           'Immediate news':bot(event(delay=0)),'One day later':bot(event(delay=2)),
           'Old absence rules':old}
    # Conservative additions on otherwise flat days or reductions in lots.
    out['Volatility cap'] = np.where(v5>50,np.clip(base,-1,1),base)
    out['Volatility tilt'] = np.sign(base)*np.minimum(np.where(base>0,2,3),np.rint(abs(base)*40/v5))
    out['Price extremes'] = np.where(P>3000,-1,np.where(P<2200,1,0))
    out['Add extremes'] = np.where(W<2,out['Price extremes'],base)
    out['Two-day momentum'] = np.where(late,np.sign(P-lag(P,2)),0)
    out['Thu follow Wed'] = np.where(W==3,np.sign(prev),0)
    out['Late momentum short'] = np.where(late&(base==0)&(~mom2)&(~Q),-1,base)
    return out

def sensitivity():
    grid = []
    params = list(product([.4,.5,.55,.6,.65,.7,.75,.8],[50,75,100,150,200],[1,2,3,5],[0,1,2]))
    pool = []
    for th,sc,look,fri in params:
        q = bot(event(th),sc,look,fri)
        pool.append(q)
        row = dict(th=th,scale=sc,lookback=look,fri=fri)
        for tag,l,u in [('full',0,N),('early',0,870),('last',870,N)]:
            row[tag] = sr(bpnl(q,l,u)[0])
        grid.append(row)
    grid = pd.DataFrame(grid)
    grid.to_csv(OUT/'sizing_grid.csv',index=False)
    print('Grid Sharpe quantiles',grid[['early','last','full']].quantile([0,.1,.5,.9,1]))
    print(grid.groupby('th')[['early','last','full']].median())
    selected = np.zeros(N)
    choices = []
    for l in range(435,N,145):
        scores = [sr(bpnl(q,0,l)[0]) for q in pool]
        j = np.argmax(scores)
        selected[l:l+145] = pool[j][l:l+145]
        choices.append([l,*params[j],scores[j],sr(bpnl(pool[j],l,l+145)[0]),sr(bpnl(base,l,l+145)[0])])
    picks = pd.DataFrame(choices,columns=['start','th','scale','lookback','fri','train','forward','running'])
    picks.to_csv(OUT/'selection.csv',index=False)
    print(picks)
    return selected

def price_set():
    # All price inputs are available by the decision close. No bar highs, lows or volume required.
    f = {'log price':np.log(P),'opening price':P,'last volatility':lag(rv)}
    for k in [1,2,3,4,5,10,20,40,60,120]:
        x = np.log(P/lag(P,k,P[0]))*10000
        f[f'return {k}'] = x
        f[f'absolute move {k}'] = abs(x)
        f[f'direction {k}'] = np.sign(x)
        f[f'scaled trend {k}'] = x/v5
        f[f'rms {k}'] = lag(np.sqrt(avg(rv**2,k)),initial=40)
        f[f'up share {k}'] = lag(avg((R>0).mean(1),k))
        if k>1:
            f[f'SMA {k}'] = P/avg(P,k)-1
            f[f'EMA {k}'] = P/pd.Series(P).ewm(span=k,adjust=False).mean().to_numpy()-1
            f[f'RSI proxy {k}'] = avg(prev,k)/np.maximum(1,avg(abs(prev),k))
    for k in range(1,6):
        for i in range(0,12,3):
            f[f'day -{k} hours {8+i}-{10+i}'] = lag(R[:,i:i+3].sum(1),k)
        f[f'day -{k} open bar'] = lag(R[:,0],k)
        f[f'day -{k} close bar'] = lag(R[:,-1],k)
        f[f'day -{k} change'] = lag(D,k)
        f[f'day -{k} close rank'] = lag((C[:,-1]-C.min(1))/np.maximum(np.ptp(C,axis=1),.5),k)
    f['short vs long vol'] = v5/lag(np.sqrt(avg(rv**2,40)),initial=40)
    dates = pd.to_datetime(d.date)
    f['day of month'] = dates.dt.day
    f['days to end'] = dates.dt.days_in_month-dates.dt.day
    f['alternating weeks'] = (T//5)%2
    return pd.DataFrame(f)

def screen():
    # See whether a new feature explains returns left over within known groups.
    z = price_set()
    extra = {}
    for k in [0,1,2]:
        for key in count:
            extra[f'{key} count lag{k}'] = lag(count[key],k)
            extra[f'{key} max lag{k}'] = lag(strength[key],k)
    for key in ('TRA_af_n','TRA_af_p','TRA_in_n','TRA_pr_n'):
        for k in [2,3,5,10]:
            extra[f'{key} frequency {k}'] = avg((strength[key]>=.6).to_numpy(),k)
    z = pd.concat([z,pd.DataFrame(extra)],axis=1)
    print('Features',z.shape)
    groups = {'All':W>=0,'MonTue':W<2,'WedFri':eligible,'Wed':wed,'ThuFri':late,
              'WedFri event':eligible&Q,'WedFri no event':eligible&~Q,
              'ThuFri event':late&Q,'ThuFri no event':late&~Q}
    wild(z,groups,D,"residual_wild.csv")
    records=[]
    for group,mask in groups.items():
        tab = pd.DataFrame(index=z.columns)
        for e in range(3):
            ids = mask & (E==e)
            # For diagnostics only. Remove historical effects separately within each third.
            b = z[ids].assign(target=D[ids])
            keys = [W[ids],Q[ids],old[ids] if e<2 else np.zeros(ids.sum())]
            b = b - b.groupby(keys).transform('mean')
            vals = b.to_numpy()
            x = vals[:,:-1]
            a = vals[:,-1]
            tab[f'z{e}'] = (x.T@a)/np.maximum(1e-8,np.linalg.norm(x,axis=0)*np.linalg.norm(a))*np.sqrt(len(a))
        tab['group'] = group
        tab['feature'] = tab.index
        tab['early'] = (tab.z0+tab.z1)/np.sqrt(2)
        records.append(tab)
    allz = pd.concat(records,ignore_index=True)
    allz = allz.sort_values('early',key=abs,ascending=False)
    allz.to_csv(OUT/'residual_screen.csv',index=False)
    print(allz.head(10).round(2).to_string(index=False))
    print('Consistent across eras',allz[(allz.z0*allz.z1>0)&(allz.early*allz.z2>0)&(allz.z2.abs()>1.96)].head(12).round(2).to_string(index=False))

def news_search(reps=1999):
    # Same-weekday, same-era permutations of 3-week blocks of daily market returns.
    # A common permutation is used across all tested features and weekday subsets.
    rng = np.random.default_rng(634)
    blocks = np.arange(N).reshape(3,29,15)
    order = rng.random((reps,3,29)).argsort(axis=2)
    ix = blocks[np.arange(3)[None,:,None],order].reshape(reps,N)
    ix = np.vstack([T,ix])
    names, xx = [], []
    for code,th,k in product(strength.columns,[.01,.4,.5,.6,.7,.8],range(5)):
        names.append((code,th,k))
        xx.append(event(th,k,code))
    X = np.column_stack(xx).astype(float)
    # No prehistory is imputed as an event. Lagged rows at the start have zero exposure.
    y = D.copy()
    for i in range(3):
        for w in range(5):
            b = (E==i)&(W==w)
            X[b] -= X[b].mean(axis=0)
            y[b] -= y[b].mean()
    X = X.astype(np.float32)
    Y = y[ix].astype(np.float32)
    cross = np.array([Y[:,j::5]@X[j::5] for j in range(5)])
    subsets = {'All':range(5),'Wed-Fri':[2,3,4],'Mon-Tue':[0,1],'Thu-Fri':[3,4]}
    subsets.update({day:[j] for j,day in enumerate(['Mon','Tue','Wed','Thu','Fri'])})
    mx = np.zeros(reps+1)
    table = []
    for name,days in subsets.items():
        b = np.isin(W,list(days))
        sx = (X[b]**2).sum(axis=0)
        valid = np.where(sx>=16)[0]
        z = cross[list(days)].sum(axis=0)[:,valid]
        z *= np.sqrt(b.sum()) / (np.linalg.norm(y[b])*np.sqrt(sx[valid]))
        mx = np.maximum(mx,abs(z).max(axis=1))
        for j,k in enumerate(valid):
            table.append((*names[k],name,z[0,j],(abs(z[:,j])>=abs(z[0,j])).mean()))
    tab = pd.DataFrame(table,columns=['code','threshold','lag','days','stat','point_p'])
    tab['max_p'] = [np.mean(mx>=abs(v)-1e-5) for v in tab.stat]
    tab = tab.sort_values('stat',key=abs,ascending=False)
    print('News search size',len(tab),'95% cutoff',np.percentile(mx[1:],95))
    print(tab.drop_duplicates('code').head(8))
    print(tab[(tab.code=='TRA_af_n')&(tab.lag==1)&(tab.days=='Wed-Fri')])
    tab.to_csv(OUT/'news_search.csv',index=False)
    pd.Series(mx[1:],name='null_max').to_csv(OUT/'news_null.csv',index=False)

def new_overlay(k=20,cut=2):
    # Cap the event shorts at one lot during low net displacement.
    move = abs(np.log(P/lag(P,k,P[0])))*100
    return np.where((T>=k)&(move<cut)&(base<0),-1,base)

def measure(qs, tag='running'):
    rows = []
    for key,q in qs.items():
        for name,l,u in [('full',0,N),('start',0,435),('middle',435,870),('end',870,N),
                         ('forward',435,N),('recent',N-170,N)]+[(f'S{i+1}',l,u) for i,(l,u) in enumerate(folds())]:
            rows.append(dict(strategy=key,period=name,start=d.date[l],end=d.date[u-1],**metrics(q,l,u)))
    pd.DataFrame(rows).to_csv(OUT/(tag+'_metrics.csv'),index=False)
    print(pd.DataFrame(rows).pivot(index='strategy',columns='period',values='sharpe')
          [['start','middle','end','full','forward','recent']].round(3).to_string())
    ci = []
    for block in [1,4,8]:
        for start in [0,870]:
            sim = bootstrap(qs,lo=start,block=block)
            for key,v in sim.items():
                a,b = np.quantile(v,[.025,.975])
                delta = v-sim['Running bot']
                c,e = np.quantile(delta,[.025,.975])
                ci.append(dict(strategy=key,block=block,start=start,low=a,high=b,delta_low=c,
                               delta_high=e,share_higher=(delta>0).mean()))
    ci = pd.DataFrame(ci)
    ci.to_csv(OUT/(tag+'_intervals.csv'),index=False)
    print(ci[(ci.start==0)&(ci.block==4)].round(3).to_string(index=False))

def ml():
    # Expanding estimation, fixed complexity. The core rule remains the prior.
    f = price_set()
    f = f[['return 1','return 2','return 5','return 20','return 60','absolute move 10',
           'absolute move 20','absolute move 5','rms 5','rms 20','short vs long vol',
           'log price','day -1 open bar','day -1 close bar','day -1 close rank']]
    z = f.assign(event=Q.astype(float),wed=wed.astype(float),thu=(W==3).astype(float))
    for col in ['return 1','return 2','absolute move 10','absolute move 20','rms 5']:
        z['interaction '+col] = z[col]*Q
    res = {name:np.zeros(N,dtype=int) for name in ['Ridge','Extra trees','Ridge blend','Trees blend']}
    for i in range(435,N,145):
        train = (T<i)&eligible
        test = (T>=i)&(T<i+145)&eligible
        # The legacy signal is a nuisance variable on Fridays. Leave it out of
        # the forecast, and clip the response for robustness to old extreme moves.
        sc = StandardScaler().fit(z[train])
        a,b = [sc.transform(z[x]).clip(-3,3) for x in (train,test)]
        for name,blend,m in [('Ridge','Ridge blend',Ridge(alpha=100)),
                             ('Extra trees','Trees blend',ExtraTreesRegressor(n_estimators=160,min_samples_leaf=20,
                              max_features=.65,random_state=196,n_jobs=1))]:
            pred = m.fit(a,D[train].clip(-300,300)).predict(b)
            res[name][test] = np.rint(pred/25).clip(-3,2)
            res[blend][test] = np.rint(.5*base[test]+.5*pred/25).clip(-3,2)
    return res

def forward():
    models = {'Running bot':base,'Core':simple,'Grid selector':sensitivity(),**ml()}
    rec = []
    for name,q in models.items():
        for i,j in [(435,N)]+[(k,k+145) for k in range(435,N,145)]:
            rec.append(dict(model=name,start=i,end=j,**metrics(q,i,j)))
    tab = pd.DataFrame(rec)
    print(tab[tab.end-tab.start>145].round(3).to_string(index=False))
    tab.to_csv(OUT/'walk_forward.csv',index=False)

def wild(features,groups,targets,path,reps=1999):
    # Cluster score contributions summed within 3-week blocks, then sign-flipped
    # together across every feature. Approximate null, robust to common shocks.
    rng = np.random.default_rng(909)
    signs = rng.choice([-1.,1.],size=(reps+1,N//15)).astype(np.float32)
    signs[0] = 1
    mx = np.zeros(reps+1)
    tables = []
    for name,ids in groups.items():
        mat = features.to_numpy(dtype=float).copy()
        a = np.asarray(targets).copy()
        # Remove means for the known event & legacy regimes within weekday/era.
        key = (E*5+W)*20 + Q*10 + np.where(E<2,old+2,0)
        for s in np.unique(key[ids]):
            ix = (key==s)&ids
            mat[ix] -= mat[ix].mean(0)
            a[ix] -= a[ix].mean()
        score = (mat*(ids*a)[:,None]).reshape(-1,15,mat.shape[1]).sum(1)
        norm = np.linalg.norm(score,axis=0)
        valid = (norm>1e-6) & ((abs(score)>1e-6).sum(axis=0)>=12)
        v = signs @ (score[:,valid]/norm[valid]).astype(np.float32)
        mx = np.maximum(mx,abs(v).max(1))
        tables.append(pd.DataFrame(dict(group=name,feature=features.columns[valid],stat=v[0],
                         raw_p=(np.abs(v)>=np.abs(v[0])-1e-5).mean(0))))
    result = pd.concat(tables,ignore_index=True).sort_values('stat',key=abs,ascending=False)
    result['adjusted_p'] = [(mx>=abs(v)-1e-5).mean() for v in result.stat]
    result.to_csv(OUT/path,index=False)
    print(path,len(result),'cutoff',np.percentile(mx[1:],95))
    print(result.head(10).round(4).to_string(index=False))

def intraday():
    # At each hour of publication eligibility, test next 1, 3 and remaining
    # same-day returns. Remove weekday/era/hour means. Block wild null by week group.
    rng = np.random.default_rng(708)
    signs = rng.choice([-1.,1.],size=(2000,N//15))
    signs[0] = 1
    mx = np.zeros(len(signs))
    z = n[(n.window=='intraday')&(first<len(h))].copy()
    z['bar'] = first[z.index]
    x = z.pivot_table(index='bar',columns='code',aggfunc='max',values='strength',fill_value=0).reindex(np.arange(12*N),fill_value=0)
    rows = []
    for k in [1,3,12]:
        ret = np.zeros_like(R)
        for j in range(1,12):
            ret[:,j] = R[:,j:min(12,j+k)].sum(axis=1)
        if k==3:
            ret[:,10:] = 0
        for e,w in product(range(3),range(5)):
            ids = (E==e)&(W==w)
            ret[ids] -= ret[ids].mean(0)
        for th in [.01,.4,.6,.8]:
            u = (x.to_numpy()>=th).astype(float)
            score = (ret.ravel()[:,None]*u).reshape(-1,180,u.shape[1]).sum(axis=1)
            valid = (abs(score)>0).sum(axis=0)>=12
            v = signs@(score[:,valid]/np.linalg.norm(score[:,valid],axis=0))
            mx = np.maximum(mx,abs(v).max(1))
            for j,col in enumerate(x.columns[valid]):
                obs = (x[col].to_numpy()>=th)&(ret.ravel()!=0)
                rows.append([col,k,th,obs.sum(),ret.ravel()[obs].mean(),v[0,j]])
    tab = pd.DataFrame(rows,columns=['code','hours','threshold','bars','mean_excess_log_bp','stat'])
    tab['max_p'] = [(mx>=abs(v)-1e-5).mean() for v in tab.stat]
    tab = tab.sort_values('stat',key=abs,ascending=False)
    print('Intraday tests',len(tab))
    print(tab.head(6))
    tab.to_csv(OUT/'intraday.csv',index=False)

def timing_stress():
    rows = []
    for k in range(6):
        idx = T[(W<=2)&(T<N-1-k)]
        b = event(.60,0)[idx+1]
        a = idx+1+k
        for i in [0,1,2,-1]:
            region = E[idx]==i if i>=0 else np.ones(len(idx),bool)
            event_r, other_r = D[a[b&region]],D[a[~b&region]]
            rows.append([k+1,i,len(event_r),event_r.mean(),other_r.mean(),event_r.mean()-other_r.mean()])
    pd.DataFrame(rows,columns=['days_from_publication','era','event_count','event','other','gap']).to_csv(OUT/'timing.csv',index=False)
    rows = []
    for k in range(5,41):
        move = np.log(P/lag(P,k,P[0]))*100
        for cut in [1,2,3,4,5]:
            q = new_overlay(k,cut)
            rows.append([k,cut]+[sr(bpnl(q,l,u)[0]) for l,u in [(0,N),(0,435),(435,870),(870,N)]])
    moves = pd.DataFrame(rows,columns=['look','cut','full','start','middle','end'])
    moves.to_csv(OUT/'move_grid.csv',index=False)
    print('Move grid',moves.describe().round(3))
    print('Beat bot in all thirds',((moves.start>sr(bpnl(base,0,435)[0]))&(moves.middle>sr(bpnl(base,435,870)[0]))&(moves.end>sr(bpnl(base,870,N)[0]))).sum())
    print('Stress')
    for delay,cost in product([0,1,2],[2.5,5,10]):
        print(delay,cost,metrics(base,cost=cost,delay=delay))
    r,pnl = bpnl(base)
    wk = pnl.reshape(-1,60).sum(1)
    print('Weekly wins',sum(wk>0),'10 largest weeks share',np.sort(wk)[-10:].sum()/wk.sum(),
          'Sharpe after removing ten best weeks',sr(r.reshape(-1,60)[np.argsort(wk)[:-10]]))
    print('Volatility forecast', [round(np.corrcoef(v5[E==i],rv[E==i])[0,1],2) for i in range(3)])
    for k in [10,20]:
        m = abs(np.log(P/lag(P,k,P[0])))*100
        for s in [m<2,(m>=2)&(m<5),m>=5]:
            b = s&eligible&Q&(T>=k)
            print('Event |move|',k,b.sum(),D[b].mean(),np.median(D[b]),(D[b]<0).mean())
    # Uncertainty of the fixed rule association and a wrong-week placebo.
    rng = np.random.default_rng(1220)
    def effect(y,q):
        return (y*q).sum(axis=-1)/q.sum(axis=-1)-(y*(~q)).sum(axis=-1)/(~q).sum(axis=-1)
    ix = ((rng.integers(261,size=(10000,66,1))+np.arange(4))%261).reshape(10000,-1)[:,:261]
    yy = D[eligible].reshape(-1,3)[ix].reshape(len(ix),-1)
    qq = Q[eligible].reshape(-1,3)[ix].reshape(len(ix),-1)
    print('Gap CI',np.quantile(effect(yy,qq),[.025,.975]))
    vals = []
    for _ in range(1999):
        order = rng.random((3,29)).argsort(axis=1)
        shuffled = Q.reshape(3,29,15)[np.arange(3)[:,None],order].ravel()
        vals.append(sr(bpnl(bot(shuffled))[0]))
    print('Placebo Sharpe',np.quantile(vals,[.025,.5,.975,1]),'meet or beat',sum(np.array(vals)>=sr(r)))
    pd.Series(vals,name='sharpe').to_csv(OUT/'placebos.csv',index=False)

def all_tests():
    match()
    news_search()
    screen()
    intraday()
    forward()
    timing_stress()
    qs = candidates()
    qs.update({'10-day cap':new_overlay(10),'20-day cap':new_overlay(20),
               'Tuesday rebound':np.where(W==1,event(.6,4).astype(int),base),
               'Mon and Tue rebound':np.where(W<2,event(.6,4).astype(int),base),
               'Both changes':np.where(W<2,event(.6,4).astype(int),new_overlay())})
    measure(qs)
    # A session-period policy shock test. Fix the previous week's publication
    # and aggregate Tuesday returns only after there is a prior Tuesday.
    for i in [0,1,2,-1]:
        a = (W==1)&(T>=5)&((E==i) if i>=0 else True)
        b = event(.6,4)
        print('Tuesday rebound',i,sum(a&b),D[a&b].mean(),D[a&~b].mean())
    print('20-day move by direction (event days)')
    x = np.log(P/lag(P,20,P[0]))*100
    for sub in [x<=-5,x>=5]:
        ids = (T>=20)&eligible&Q&sub
        print(ids.sum(),D[ids].mean(),np.median(D[ids]))
    print('Analysis complete')

if __name__=='__main__':
    all_tests()
