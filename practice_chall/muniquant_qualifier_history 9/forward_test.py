"""Exploratory forward fits and resampling for Challenge 9. Data are already inspected."""
import math
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
from compare import *
from research import h, corr, bh, stats
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

def build():
    vol=pd.Series(D).rolling(30,min_periods=10).std().shift().fillna(145).clip(65,300).to_numpy()
    volh=pd.Series(r).rolling(120,min_periods=30).std().shift().fillna(40).clip(20,75).to_numpy()
    p=(n.category=="PHYSICAL_DEMAND")
    e=(n.category=="ENERGY_COSTS")
    u=(n.category=="SUPPLY_DISRUPTION")
    sign=n.sign
    late=n.window=="after_close"
    absent=(running(p & (sign<0) & late)==0).astype(float)
    z=hourly(past(D,3)/vol)
    core={"rev":-np.sign(z),"mag":-z,"missing":absent,"combo":(z<0)*absent,
          "lag45":hourly((past(D,4)+past(D,5))/vol),"lag8":hourly(past(D,8)/vol),
          "lag12":hourly(past(D,12)/vol),"delayed":before(24,30)/(volh*np.sqrt(24))}
    extra={}
    for k in [1,2,4,5,6,7,8,9,10,11,12]:
        extra["sign"+str(k)]=hourly(np.sign(past(D,k)))
        if k not in [8,12]:
            extra["val"+str(k)]=hourly(past(D,k)/vol)
    for k in [6,12,24,48,96,240]:
        extra['move'+str(k)]=before(k)/(volh*np.sqrt(k))
        avg=pd.Series(op).ewm(span=k,adjust=False).mean().to_numpy()
        extra['ema'+str(k)]=10000*np.log(op/avg)/(volh*np.sqrt(k))
    extra['vol']=volh
    extra['intraday']=np.log(op/hourly(op[::12]))*1e4/volh
    extra['hour']=T%12
    extra['yesterday']=hourly(past(np.sign(R).sum(1),1))
    extra['3d_intraday']=hourly(past(R[:,1:].sum(1),3)/vol)
    extra['3d_open']=hourly(past(R[:,0],3)/vol)
    extra['up_hours']=hourly(past(np.sign(R).sum(1),3))
    extra['hh']=before(12,36)/volh
    base={"energy":running(e&~late,-sign),"physical":running(p,sign),"supply":running(u,-sign),
          "cluster":running(e&~late,-sign)*(abs(running(e&~late,-sign))>=2),
          "demand_strength":running(p,n.strength*sign)}
    news={}
    for name,mask in [('e',e),('p',p),('s',u)]:
        for wind in ['after_close','pre_open','intraday']:
            sub=mask&(n.window==wind)
            news[name+wind]=running(sub,sign)
            news[name+wind+'count']=running(sub)
            news[name+wind+'str']=running(sub,sign*n.strength)
        news[name+'last']=hourly(past(running(mask,sign)[11::12],1))
        news[name+'burst']=running(mask)
        news[name+'surprise']=running(mask,sign)*np.sign(z)
    news['lag3_count']=hourly(past(running(n.sign!=0)[11::12],3))
    news['lag3_energy']=hourly(past(running(e,sign)[11::12],3))
    news['lag3_demand']=hourly(past(running(p,sign)[11::12],3))
    news['positive_rare']=running(p&(sign>0)&(~late))
    news['count']=running(n.sign!=0)
    for cat in sorted(n.category.unique()):
        news[cat]=running(n.category==cat,n.strength*sign)
    for name,ft in [('core',core),('price',extra),('net',base),('article',news)]:
        for k,x in ft.items():
            assert len(x)==len(r) and np.isfinite(x).all(),(name,k)
    return core,extra,base,news,volh


def feature_scan(groups,volh):
    ans=[]
    for g,group in zip(['core','other price','net','other news'],groups):
        for name,x in group.items():
            line=[g,name]
            for start,end in [(10,600),(600,1200),(1200,1657),(1657,N),(LATE,N)]:
                xx=x.reshape(-1,12)[start:end]
                yy=(r/volh).reshape(-1,12)[start:end]
                # Center each predictor on earlier dates at the same hour. Within-block
                # demeaning would let later prices contaminate tests of trend indicators.
                base=pd.DataFrame(x.reshape(-1,12)).rolling(120,min_periods=10).mean().shift(1)
                vals=((xx-base.to_numpy()[start:end])*yy).sum(axis=1)
                line.append(hac_t(vals,np.arange(len(vals)),8) if np.std(vals)>1e-10 else 0.)
            ans.append(line)
    df=pd.DataFrame(ans,columns=['group','feature','first','middle','develop','final','post'])
    df["q_post"]=bh(2*stats.norm.sf(abs(df.post)))
    df.to_csv(OUT/'features.csv',index=False)
    print(df.loc[df.post.abs().nlargest(14).index].round(2).to_string(index=False))


def walk(groups,volh):
    # Any model at a rebalance uses strictly earlier hours. All features are known at the open.
    a,b,c,d=groups
    models={'core':a,'price':a|b,'combined':a|c,'broad':a|b|c|d}
    X={k:np.column_stack(list(ft.values())) for k,ft in models.items()}
    y=r/volh
    preds={k:np.zeros(len(T)) for k in [*models,'trees']}
    for day in range(300,N,42):
        train=slice(12*max(10,day-504),12*day)
        test=slice(12*day,12*(day+42))
        weights=2**((np.arange(len(y[train]))-len(y[train]))/(12*200))
        for k,v in X.items():
            avg=v[train].mean(axis=0)
            sd=v[train].std(axis=0).clip(.05)
            trainx=((v[train]-avg)/sd).clip(-3,3)
            testx=((v[test]-avg)/sd).clip(-3,3)
            model=Ridge(alpha=weights.sum()*(1 if k!='broad' else 3))
            model.fit(trainx,y[train],sample_weight=weights)
            predictions=model.predict(testx)
            preds[k][test]=predictions / max(.03,model.predict(trainx).std())
            if k=='broad':
                tree=HistGradientBoostingRegressor(max_iter=35,max_leaf_nodes=5,min_samples_leaf=250,
                       learning_rate=.07,l2_regularization=100,early_stopping=False,random_state=9)
                tree.fit(trainx,y[train],sample_weight=weights)
                preds['trees'][test]=tree.predict(testx)/max(.04,tree.predict(trainx).std())
    preds['ensemble']=np.mean([u.clip(-2,2) for u in preds.values()],axis=0)
    return preds


def bootstrap(scores):
    rng=np.random.default_rng(90)
    keys=list(scores)
    vals=np.stack([pnl(path(scores[k]))[1][12*LATE:].reshape(-1,12) for k in keys])
    count=vals.shape[1]
    def perf(w):
        m=w@vals.sum(axis=2).T/(12*count)
        v=w@(vals*vals).sum(axis=2).T/(12*count)-m*m
        return m/np.sqrt(v)*np.sqrt(SESSION)
    base=perf(np.ones(count))
    output=[]
    for span in [5,15,30]:
        idx=rng.integers(count,size=(3000,math.ceil(count/span)))
        blocks=(idx[:,:,None]+np.arange(span))%count
        samples=blocks.reshape(len(idx),-1)[:,:count]
        weights=np.zeros((len(idx),count))
        np.add.at(weights,(np.arange(len(idx))[:,None],samples),1)
        sim=perf(weights)
        for k,name in enumerate(keys):
            diff=sim[:,k]-sim[:,0]
            output.append([span,name,base[k],*np.quantile(sim[:,k],[.025,.975]),
                           base[k]-base[0],*np.quantile(diff,[.025,.975]),np.mean(diff>0)])
    ret=pd.DataFrame(output,columns=['block_days','strategy','post','lo','hi','vs_incumbent','delta_lo','delta_hi','fraction_better'])
    ret.to_csv(OUT/'paired_block.csv',index=False)
    print(ret[ret.block_days==15].round(2).to_string(index=False))


def conditions():
    f=pd.DataFrame(dict(day=days,ret=D,lag3=past(D,3),news=past(np.bincount(ix[ix>=0]//12,minlength=N),3),
        energy=past(running((n.category=='ENERGY_COSTS')&(n.window=='intraday')&(n.sign<0))[11::12],3),
        absent=running((n.category=='PHYSICAL_DEMAND')&(n.window=='after_close')&(n.sign<0))[::12]==0))
    f['lag_dir']=np.sign(f.lag3)
    f['excess']=f.ret-f.ret.shift().rolling(60,min_periods=20).mean()
    f['era']=np.where(f.index<600,'first',np.where(f.index<1200,'middle','recent'))
    f['activity']=np.where(f.news<10,'quiet','busy')
    for var in ['absent','energy','activity']:
        out=f.iloc[3:].groupby(['era',var,'lag_dir']).agg(n=('ret','size'),raw=('ret','mean'),adjusted=('excess','mean'),sd=('ret','std'))
        out.to_csv(OUT/('lag3_'+var+'.csv'))
        print(out.round(2).to_string())


if __name__=='__main__':
    with threadpool_limits(1):
        *groups,volh=build()
        print("Feature count",sum(map(len,groups)))
        feature_scan(groups,volh)
        conditions()
        base,_=generate()
        pred=walk(groups,volh)
        testscores={k:base[k] for k in ['incumbent','conditional','initial','lag3_sign','no_hourly','stable_only','stable_75','stable_25','cycle_3_8_12']}
        testscores.update(pred)
        testscores['hybrid']=.5*pred['ensemble']+.5*base['incumbent']
        bootstrap(testscores)
        out=[]
        for k,v in testscores.items():
            roll=rolling(v).iloc[LATE:]
            out.append([k,roll.S2040.min(),roll.S2040.quantile(.1),roll.S2040.median(),roll.S2040.iloc[-1],(roll.net>0).mean(),roll.trades.min()])
        res=pd.DataFrame(out,columns=['strategy','min','p10','median','last','positive','minimum_trades'])
        res.to_csv(OUT/'forward_models.csv',index=False)
        print(res.round(2).to_string(index=False))
