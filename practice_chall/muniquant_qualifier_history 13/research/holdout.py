"""Separate forward evaluation. Without --session, self-test against the final historical slice."""
import sys
import json
from collections import defaultdict
from data13 import *
sys.path.insert(0,str(BASE))
from backtest import replay

def run(bars,news,prior,neg_history):
    assert len(bars)==2040 and bars.close.notna().all()
    events=defaultdict(list)
    aligned=news.copy()
    aligned['tradable_from_bar']=pd.to_datetime(aligned.tradable_from_bar)
    for n in aligned.to_dict('records'):
        key=n['tradable_from_bar'].strftime('%Y-%m-%d %H:%M')
        n['tradable_from_bar']=key
        events[key].append(n)
    timestamps=bars.timestamp
    daily=timestamps.iloc[::12]
    assert np.all(daily.dt.weekday.to_numpy().reshape(-1,5)==np.arange(5))
    h=bars.assign(timestamp=timestamps.dt.strftime('%Y-%m-%d %H:%M')).to_dict('records')
    from my_bot import LiveStrategy
    first=prior.iloc[11::12]
    seed=[dict(date=str(t.date()),close=close) for t,close in zip(first.timestamp,first.close)]
    baseline=replay((h,events),0)
    actual=replay((h,events),0,model=LiveStrategy(seed))
    print('ideal bot',actual)
    print('previous bot',baseline)
    rr=np.log(bars.close/bars.open).values.reshape(-1,12)*10000
    y=rr.sum(1)
    a=aligned[aligned.category=='ENERGY_COSTS'].copy()
    a['group']=a.window.str[0]+a.sentiment.str[0]
    t=a.groupby(['tradable_from_bar','group']).strength.max().unstack().reindex(index=daily,columns=['ap','pp','an']).fillna(-1.)
    f=t.to_numpy()>=.6
    s=f@np.array([1,1,-1])
    late=daily.dt.weekday.to_numpy()>=2
    p=np.array([-3,0,1,2])[s+1]*late
    no=np.where(f.all(1),0,p)
    scores=[]
    for k in [-1,0,1,2]:
        vals=y[late&(s==k)]
        scores.append(dict(score=k,n=len(vals),mean_bps=vals.mean() if len(vals) else np.nan,up=(vals>0).sum()))
    print(pd.DataFrame(scores).round(2))
    # Other candidates have no effect on the bot's orders.
    curves={'energy':p,'always short':-late.astype(int),'short two':p.clip(-2),
            'skip triple':no,'both':no.clip(-2)}
    old=np.log(prior.close/prior.open).values.reshape(-1,12)*10000
    allr=np.vstack([old,rr])
    y3=pd.Series(allr.sum(1)).shift().rolling(3).sum().values[-170:]
    vol=pd.Series(np.linalg.norm(allr,axis=1)).shift().rolling(15).mean().values[-170:]
    # Fourth note, supplied during the countdown. Same setup as links.py.
    daily_sigma=pd.Series(allr.sum(1)).shift().rolling(20).std().values[-170:]
    m=np.where(abs(y3)>.75*np.sqrt(3)*daily_sigma,-np.sign(y3),0)*(~late)
    trim=no-((no>0)&(y3>0))
    curves.update({'Link A':trim,'Mon Tue MR':m,'Link C':trim+m,'energy + Mon Tue':p+m})
    curves['three-day reversal']=-np.sign(y3)*(abs(y3)>.5*vol*np.sqrt(3))
    close=pd.concat([prior.close,bars.close],ignore_index=True)
    ratio=close.rolling(12).mean()/close.rolling(48).mean()-1
    curves['12/48 crossover']=-np.sign(ratio.shift().values[-2040:]).reshape(-1,12)
    strong=aligned[aligned.category!='ENERGY_COSTS'].groupby('tradable_from_bar').strength.max().reindex(daily,fill_value=0)
    op=np.zeros_like(rr)
    op[:,1:7]=(np.sign(rr[:,0])*(strong.values>=.65))[:,None]
    curves['opening continuation']=op
    neg=aligned[aligned.sentiment=='negative'].groupby('tradable_from_bar').size().reindex(timestamps,fill_value=0)
    series=pd.Series(np.r_[neg_history,neg.values])
    hrs=np.r_[np.arange(8,20),timestamps.dt.hour.values]
    hits=(series.rolling(3).sum()>=3)&(hrs>=9)
    curves['negative burst']=(hits.rolling(3).sum().values[-2040:]>0).reshape(-1,12)
    g=aligned[(aligned.category=='SUPPLY_DISRUPTION')&(aligned.window=='intraday')&
              (aligned.tradable_from_bar.dt.hour<=18)]
    g=g.assign(signed=np.where(g.sentiment=='positive',g.strength,-g.strength))
    supply=g.groupby(g.tradable_from_bar.dt.normalize()).signed.sum().reindex(daily.dt.normalize(),fill_value=0)
    z=np.zeros_like(rr)
    z[:,10:]=-np.sign(supply.values[:,None])
    curves['supply fade']=z
    out=pd.DataFrame([dict(rule=k,**metrics(pos,0,hourly=bars)) for k,pos in curves.items()])
    print(out[['rule','net_pct','trades','win_pct','hourly_sr','dd_pct']].round(5).to_string(index=False))
    print('market return %',100*(bars.close.iloc[-1]/bars.open.iloc[0]-1))
    if not actual['old_days']:
        assert np.isclose(out.set_index('rule').loc['Link C','net_pct'],actual['return_pct'])
    return actual,out,pd.DataFrame(scores),curves

def neg_before(index):
    return N[N.sign<0].groupby('tradable_from_bar').size().reindex(index,fill_value=0).values

def selftest():
    bars=H.iloc[-2040:].reset_index(drop=True)
    actual,out,scores,curves=run(bars,N,H.iloc[:-2040],neg_before(H.timestamp.iloc[-2052:-2040]))
    assert round(actual['return_pct'],5)==2.93700
    for file,pairs in [('variants',{'energy':'primary','short two':'short two','skip triple':'no triple',
                              'always short':'always short','both':'both'}),
                 ('intraday',{'three-day reversal':'3d reversal','opening continuation':'open 0.65 hold 6',
                         'negative burst':'negative 3 hold 3','supply fade':'supply 18'}),
                 ('tech',{'12/48 crossover':'xover 0.0'})]:
        baseline=pd.read_csv(OUT/f'{file}.csv').query('start==1396').set_index('rule' if file=='variants' else 'name')
        for new,original in pairs.items():
            for key in ['net_pct','trades','hourly_sr']:
                assert np.isclose(out.set_index('rule').loc[new,key],baseline.loc[original,key]),new
    link=pd.read_csv(OUT/'links.csv').query("period=='9'").set_index('rule')
    for name,k in [('Link A','A'),('Mon Tue MR','M'),('Link C','C'),('energy + Mon Tue','base + M')]:
        assert np.isclose(out.set_index('rule').loc[name,'hourly_sr'],link.loc[k,'hourly_sr'])
    print('all fourteen comparisons match the historical replay')

def session():
    js=json.loads((OUT/'session13.json').read_text())
    from my_bot import ROUND
    assert js['round']==ROUND
    ticks=pd.DataFrame(js['ticks'])
    assert len(ticks)==2040 and np.all(np.diff(ticks.step)==1)
    days=pd.bdate_range(D.date.iloc[-1]+pd.offsets.BDay(1),periods=170)
    ts=days.repeat(12)+pd.to_timedelta(np.tile(np.arange(8,20),170),unit='h')
    x=ticks.mid.astype(float).values
    bars=pd.DataFrame(dict(timestamp=ts,open=np.r_[D.close.iloc[-1],x[:-1]],close=x))
    news=pd.DataFrame(js['news'])
    actual,out,scores,curves=run(bars,news,H,neg_before(H.timestamp.iloc[-12:]))
    print('server',js['account'])
    if not actual['old_days']:
        exposure=np.repeat(curves['Link C'],12)
        exposure[0]=0
        realized=pd.read_csv(OUT/'realized_path.csv')
        prior=np.r_[0,realized.position_after_fill.values[:-1]]
        print('mismatched bars',sum(prior!=exposure))
        assert np.array_equal(exposure,prior)
    # Paired Friday-to-Friday review. Draw four-week circular blocks.
    def flow(pos):
        lots=np.repeat(pos,12)
        lots[0]=0
        pnl=25*(lots*(bars.close-bars.open).values-abs(np.diff(lots,prepend=0))*bars.open.values*.00025)
        pnl[-1]-=25*abs(lots[-1])*bars.close.iloc[-1]*.00025
        return pnl
    rng=np.random.default_rng(1002)
    ix=((rng.integers(0,34,size=(10000,9,1))+np.arange(4))%34).reshape(10000,-1)[:,:34]
    def sim(pnl):
        r=(pnl/(1e6+pnl.cumsum()-pnl)).reshape(34,60)
        mu=r.mean(1)[ix].mean(1)
        return mu/np.sqrt((r*r).mean(1)[ix].mean(1)-mu*mu)
    old=flow(curves['energy'])
    new=flow(curves['Link C'])
    diff=sim(new)-sim(old)
    print('paired Sharpe difference interval',np.quantile(diff,[.025,.975]))
    print('standalone short',metrics(np.minimum(curves['Link A'],0),0,hourly=bars)['net_pct'])
    print('standalone long',metrics(np.maximum(curves['Link A'],0),0,hourly=bars)['net_pct'])
    print('annualized',np.sqrt(3024)*np.array([out.iloc[0].hourly_sr,
                                      actual['hourly_sharpe']]))
    pd.DataFrame(dict(step=ticks.step,original=old.cumsum(),link_c=new.cumsum())).to_csv(OUT/'holdout_paths.csv',index=False)
    print('difference best week',np.max((new-old).reshape(34,60).sum(1)))
    print('actual minus ideal P&L',js['account']['pnl']-1e4*actual['return_pct'])
    out.to_csv(OUT/'holdout.csv',index=False)
    scores.to_csv(OUT/'holdout_scores.csv',index=False)
    (OUT/'ideal.json').write_text(json.dumps(actual,indent=2)+'\n')
if __name__=='__main__':
    if '--session' in sys.argv: session()
    else:selftest()
