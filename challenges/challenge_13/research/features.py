"""Causal daily feature families and rolling predictive tests."""
from data13 import *
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def features():
    out={}
    def add(k,x):
        v=np.asarray(x,dtype=float)
        assert len(v)==len(Y),k
        out[k]=np.nan_to_num(v,nan=0.,posinf=0.,neginf=0.)
    def lag(x,k=1):
        return pd.Series(x).shift(k)
    def newsagg(n,col,how):
        return n.groupby('available')[col].agg(how).reindex(D.index,fill_value=0)
    # Reconstruct intraday ranges only from completed hourly closes and the open.
    # The client does not promise historical hourly high/low in its live stream.
    c=np.cumsum(R,axis=1)
    lo=np.minimum(c.min(1),0);hi=np.maximum(c.max(1),0)
    y=lag(Y)
    rv=lag(V)
    close=D.close.shift()
    for j in range(1,11):
        add(f'price.lag{j}',lag(Y,j))
    for k in [2,3,4,5,8,10,15,20,40,60,100]:
        m=y.rolling(k)
        add(f'price.ret{k}',m.sum())
        add(f'price.risk_adjusted{k}',m.sum()/(rv.rolling(k).mean()*np.sqrt(k)))
        add(f'price.efficiency{k}',m.sum()/y.abs().rolling(k).sum())
        add(f'price.ema_gap{k}',1e4*(close/close.ewm(span=k,adjust=False).mean()-1))
        add(f'price.range_rank{k}',(close-close.rolling(k).min())/(close.rolling(k).max()-close.rolling(k).min()))
        add(f'risk.realized{k}',rv.rolling(k).mean())
    for k in [3,7,14,28]:
        up=y.clip(lower=0).ewm(alpha=1/k,adjust=False).mean()
        down=(-y).clip(lower=0).ewm(alpha=1/k,adjust=False).mean()
        add(f'price.rsi{k}',up/(up+down))
    for j in range(12):
        add(f'path.hour{j+8}',lag(R[:,j]))
    for n in [2,3,4,6,8]:
        add(f'path.first{n}',lag(c[:,n-1]))
        add(f'path.last{n}',lag(Y-c[:,-n-1]))
        add(f'path.reversal{n}',lag(c[:,n-1]-(Y-c[:,-n-1])))
    add('path.range',lag(hi-lo))
    add('path.location',lag((Y-lo)/np.maximum(hi-lo,1)))
    add('path.up_count',lag((R>0).sum(1)))
    add('path.downside_ratio',lag(np.minimum(R,0).__pow__(2).sum(1)/V**2))
    add('risk.volatility_shock',rv/rv.rolling(20).mean())
    add('risk.lag_volume',D.volume_lots.shift())
    add('risk.volume_shock',D.volume_lots.shift()/D.volume_lots.shift().rolling(20).mean())
    add('risk.vol_x_ret',rv*y)
    add('risk.volume_x_ret',D.volume_lots.shift()*y)
    for i in range(5):
        add(f'calendar.weekday{i}',W==i)
    for i in [5,10,20,21,63,126,252]:
        ix=np.arange(len(Y))
        add(f'calendar.cos{i}',np.cos(2*np.pi*ix/i))
        add(f'calendar.sin{i}',np.sin(2*np.pi*ix/i))
    for i in range(12):
        add(f'calendar.month{i+1}',D.date.dt.month==i+1)
    add('calendar.first',D.date.dt.day<=5)
    add('calendar.last',(D.date+pd.offsets.MonthEnd()).dt.day-D.date.dt.day<5)
    for key,g in E.groupby('tag'):
        a=U[key]
        for k in [0,.3,.5,.6,.7,.8]:
            add(f'energy.{key}_above{k}',a>=k)
        for how in ['size','max','min','sum','mean']:
            add(f'energy.{key}_{how}',newsagg(g,'strength',how))
        mins=g.timestamp.dt.hour*60+g.timestamp.dt.minute
        for how in ['min','max']:
            add(f'energy.{key}_time_{how}',newsagg(g.assign(minute=mins),'minute',how))
        for k in [1,2,3,5]:
            add(f'energy.{key}_lag{k}',lag(a,k))
            add(f'energy.{key}_freq{k}',(a>=0).rolling(k).sum())
    for key,g in N[N.category!='ENERGY_COSTS'].groupby('category'):
        for window,sub in g.groupby('window'):
            for col,how in [('strength','size'),('signed','sum'),('sign','sum')]:
                add(f'other.{key}_{window}_{col}',newsagg(sub,col,how))
    for window,g in N.groupby('window'):
        for k in [0,.5,.7]:
            sub=g[g.strength>=k]
            for col,how in [('strength','size'),('signed','sum'),('sign','sum')]:
                add(f'breadth.{window}_{col}_{k}',newsagg(sub,col,how))
    for k in [0,.4,.5,.6,.7,.8]:
        s=(U.ap>=k).astype(int)+(U.pp>=k).astype(int)-(U.an>=k).astype(int)
        add(f'combo.score{k}',s)
        add(f'combo.no_offset{k}',s==-1)
        add(f'combo.double{k}',s==2)
        add(f'combo.signed_all{k}',s-(U.pn>=k).astype(int))
        add(f'combo.strongest{k}',(U[['ap','pp']].max(axis=1)>U.an)&(U[['ap','pp']].max(axis=1)>=k))
        add(f'combo.late{k}',s*(W>=2))
        add(f'combo.early{k}',s*(W<2))
        add(f'combo.overnight{k}',(U.ap>=k).astype(int)-(U.an>=k).astype(int))
    add('combo.net_strength',U.ap.clip(lower=0)+U.pp.clip(lower=0)-U.an.clip(lower=0))
    add('combo.spread',U[['ap','pp']].max(axis=1).clip(lower=0)-U.an.clip(lower=0))
    add('combo.pos_vs_previous',S-lag(S))
    for tag in ['ap','pp','an','ip']:
        for wd in range(5):
            add(f'interaction.{tag}_weekday{wd}',(U[tag]>=0)*(W==wd))
            add(f'interaction.{tag}_strong_weekday{wd}',(U[tag]>=.60)*(W==wd))
        for k in [1,3,5]:
            add(f'interaction.{tag}_trend{k}',(U[tag]>=0)*y.rolling(k).sum())
            add(f'interaction.{tag}_strength_trend{k}',U[tag].clip(lower=0)*y.rolling(k).sum())
    return pd.DataFrame(out)

@np.errstate(invalid='ignore',divide='ignore')
def run():
    x=features()
    print('feature count',x.shape[1])
    print(x.columns.str.split('.').str[0].value_counts())
    target=Y/np.clip(pd.Series(V).shift().rolling(15).mean().fillna(130).values,90,220)
    scores=pd.DataFrame(index=x.columns)
    # Rank features on each 170-day slice. The validation sign only depends on
    # the previous 340 days, with new weights formed at each block boundary.
    rows=[]
    groups={'price':r'^(price|path|risk)\.', 'news':r'^(energy|other|breadth)\.',
            'interaction':r'^(combo|interaction)\.', 'all':r'.'}
    for offset in FOLDS[2:]:
        train=slice(offset-340,offset);test=slice(offset,offset+170)
        train_y=target[train]
        stamp=str(D.date.iloc[offset].date())
        scores[stamp]=x.iloc[test].corrwith(pd.Series(target,index=D.index).iloc[test])*np.sqrt(170)
        for group,pattern in groups.items():
            xx=x.filter(regex=pattern)
            X=xx.to_numpy()
            a=X[train];b=X[test]
            for name,model in [
                ('ridge',make_pipeline(StandardScaler(),Ridge(alpha=4*X.shape[1]))),
                ('trees',ExtraTreesRegressor(n_estimators=120,max_features=.4,min_samples_leaf=14,
                                             max_depth=5,n_jobs=1,random_state=13))
            ]:
                pred=model.fit(a,train_y).predict(b)
                # 0.1 expected daily sigma per lot. Every reversal fits in one clip.
                p=np.rint(np.clip(pred/.1,-2,2)).astype(int)
                rows.append(dict(model=name,features=group,start=stamp,
                           ic=np.corrcoef(pred,target[test])[0,1],**metrics(p,offset)))
            # A deliberately simple feature screen to expose selection decay.
            cor=xx.iloc[train].corrwith(pd.Series(target,index=D.index).iloc[train])
            best=cor.abs().idxmax()
            val=xx[best].iloc[test]
            norm=(val-xx[best].iloc[train].mean())/xx[best].iloc[train].std()
            pos=np.rint(np.clip(norm,-2,2)*np.sign(cor[best])).astype(int)
            rows.append(dict(model='winner',features=group,start=stamp,selected=best,
                          train_ic=cor[best],ic=val.corr(pd.Series(target,index=D.index).iloc[test])*np.sign(cor[best]),
                          **metrics(pos,offset)))
    o=pd.DataFrame(rows)
    print(o.pivot(index=['model','features'],columns='start',values='hourly_sr').round(3).to_string())
    print(o[o.start=='2026-05-04'][['features','model','selected','train_ic','ic','net_pct','trades','win_pct']].round(3).to_string(index=False))
    o.to_csv(OUT/'models.csv',index=False)
    scores.to_csv(OUT/'feature_ic.csv')
    print(scores.iloc[:,-2:].dropna().sort_values(by=scores.columns[-2],key=abs,ascending=False).head(12).round(2))
if __name__=='__main__':run()
