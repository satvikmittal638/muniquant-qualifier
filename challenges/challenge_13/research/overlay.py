"""Do lagged-price forecasts add to the energy policy? Fit with prior data only."""
from data13 import *
from features import features, Ridge, StandardScaler, make_pipeline
import sys
sys.path.insert(0,str(BASE))
from my_bot import Strategy
from functools import lru_cache

@lru_cache(maxsize=1)
def day_news():
    grouped={}
    for n in E.to_dict("records"):
        n["tradable_from_bar"]=str(n["tradable_from_bar"])
        grouped.setdefault(n["when"],[]).append(n)
    return grouped

def base_positions(start):
    model=Strategy()
    grouped=day_news()
    out=[]
    phase=[]
    for day in range(start,start+170):
        if day in grouped:
            for n in grouped[day]:
                model.on_headline(n)
        model.on_bar({'bar':str(D.date.iloc[day-1].date())+' 19:00',
                      'next_bar':str(D.date.iloc[day].date())+' 08:00'},D.open[day])
        out.append(model.target)
        phase.append(model.old)
    return np.array(out,dtype=int),np.array(phase)

def forecast(x,lo,hi,reg):
    target=Y/np.clip(pd.Series(V).shift().rolling(15).mean().fillna(130).values,90,220)
    model=make_pipeline(StandardScaler(),Ridge(alpha=reg*x.shape[1]))
    model.fit(x.iloc[lo:hi],target[lo:hi])
    return model.predict(x.iloc[hi:hi+170])

def run():
    X=features()
    z=X.filter(regex=r'^(price|path|risk)\.')
    rows=[]
    families={'full':z,'lags':X.filter(regex=r'^price\.'),
              'path':X.filter(regex=r'^path\.'),
              'risk':X.filter(regex=r'^risk\.'),
              'short':z.filter(regex=r'^(?!.*(40|60|100|volume))')}
    for start in FOLDS[2:]:
        base,old=base_positions(start)
        def save(label,position,reg=4,lookback=340,group='full'):
            pos=position.copy()
            if label != "price":
                pos[old]=base[old]
            # First simulated bar cannot be traded. Constrain every change to five.
            for i in range(1,len(pos)):
                pos[i]=max(pos[i-1]-5,min(pos[i-1]+5,pos[i]))
            exposure=np.repeat(pos,12)
            exposure[0]=0
            rows.append(dict(start=start,policy=label,group=group,alpha=reg,days=lookback,
                             **metrics(exposure.reshape(-1,12),start)))
        save('base',base)
        for name,x in families.items():
            for lookback in [170,260,340,510,680]:
                if start<lookback: continue
                for reg in [1,4,16]:
                    pred=forecast(x,start-lookback,start,reg)
                    signed=np.sign(pred).astype(int)*(abs(pred)>.1)
                    save('price',signed,reg,lookback,name)
                    save('blend',np.clip(base+signed,-3,2),reg,lookback,name)
                    save('when_flat',np.where(base==0,signed,base),reg,lookback,name)
                    save('MonTue',np.where(W[start:start+170]<2,signed,base),reg,lookback,name)
    df=pd.DataFrame(rows)
    std=df[(df.alpha==4)&(df.days==340)&(df.group=='full')]
    print(std.pivot(index='start',columns='policy',values='hourly_sr').round(4).to_string())
    print(std.pivot(index='start',columns='policy',values='net_pct').round(2).to_string())
    base=df.query("policy=='base'").set_index('start').hourly_sr
    df['change']=df.hourly_sr-df.start.map(base)
    print(df.groupby(['group','policy']).change.mean().unstack().round(4))
    print(df[df.start>=1226].groupby(['group','policy']).change.mean().unstack().round(4))
    print(df[(df.start>=1226)&(df.policy=='blend')].groupby(['group','days']).change.mean().unstack().round(4))
    df.to_csv(OUT/'overlay.csv',index=False)

if __name__=='__main__':run()
