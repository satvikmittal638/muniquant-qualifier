"""Independent historical and paired scenario checks of the late review."""
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import ttest_ind
from robustness import (ROOT, N, op, cl, lr, year, factor, risk, analyst, hour, tu, we, dow,
                        production, supply, weekday_effect, coefficient, lot_path, limit,
                        pnl, resample, sharpe, recent, HOUR_SIGMA)
from verify import r
from my_bot import history, live_strategy
from backtest import replay


def sr(x):
    return x.mean(axis=-1)/x.std(axis=-1,ddof=1)


def exact_pnl(z,m):
    a=z[m].ravel()
    o,c=op[m].ravel(),cl[m].ravel()
    change=np.abs(np.diff(a,prepend=0))
    cash=25*(a*(c-o)-.00025*change*o)
    cash[-1]-=.00025*abs(a[-1])*c[-1]*25
    equity=1e6+np.r_[0,cash.cumsum()]
    assert (abs(a)*o*25<equity[:-1]).all()
    return (cash/equity[:-1]).reshape(-1,12)


def history_check():
    raw=lot_path(coefficient())
    actual=limit(raw)
    print('Clips: weekday, eligible hour, count, missed lots, raw bar bp, missed lot-bp')
    for j in range(5):
        for k in hour:
            g=(dow[:,None]==j)&(hour==k)&(raw!=actual)
            if g.any():
                print(j,k,g.sum(),round((raw-actual)[g].mean(),2),round(r[g].mean(),2),
                      round(((raw-actual)*r)[g].sum(),1))
    high=risk>np.median(risk)
    for mask in [tu&~supply,tu&supply]:
        a,b=mask&~high,mask&high
        for g in [a,b]:
            print('Tue',g.sum(),'log daily mean, daily SD, hourly SD',
                  np.round([lr[g].sum(axis=1).mean(),lr[g].sum(axis=1).std(ddof=1),lr[g].std(ddof=1)],2))
        print('daily Welch p',ttest_ind(lr[a].sum(axis=1),lr[b].sum(axis=1),equal_var=False).pvalue)
    for half in [40,60,120]:
        weights=.5**(np.arange(250)/half)
        print('Half-life, pre-session mass after 113 days',half,weights[113:].sum()/weights.sum())
    pro_open=raw.copy()
    x=coefficient()*factor
    pro_open[we,0]=np.clip(np.rint(np.sign(x[we])*np.maximum(0,abs(x[we])-5)/
                          (23*np.clip(.35+.65*risk[we],.65,1.5))),-5,5)
    events=[len(b[-1]) for b in history() if b[0][11:13]=='08']
    print('08 eligible mean var min',np.mean(events),np.var(events),min(events))
    v=((lr/HOUR_SIGMA)**2).mean(axis=1)
    print('Risk vs realized',np.corrcoef(risk,v)[0,1])
    print('Daily beta 2026',np.polyfit(factor[year==2026],(lr.sum(axis=1)-weekday_effect)[year==2026],1))
    for mask in [(year==2026)&~production,(year==2026)&production&(factor<.70),(year==2026)&production&(factor>=.70)]:
        print('2026 residualized means',mask.sum(),(lr.sum(axis=1)-weekday_effect)[mask].mean())
    signed=raw.copy()
    signed_wait=np.where(hour>=9,x[:,None]+np.minimum(60,100*.2/(.2+.8*(19-hour)/11)),0)
    negative=(we[:,None] & (analyst[:,None]>hour) & (signed_wait<0))
    signed[negative]=np.clip(np.rint(np.minimum(0,signed_wait+10)/(23*np.clip(.35+.65*risk[:,None],.65,1.5))),-2,0)[negative]
    print('Signed wait changes',np.sum(raw!=signed))
    bars=list(history())
    upgrades={'Original':actual,'Weekdays':limit(lot_path(np.zeros(N))),
              'No variance':limit(lot_path(coefficient(),np.ones(N))),
              'HL40':limit(lot_path(coefficient(250,40))),
              'HL60':limit(lot_path(coefficient(250,60))),
              'No close boost':limit(lot_path(coefficient(),close_tilt=0)),
              'Wed open':limit(pro_open),'Two clips':raw,
              'Two clips HL60':lot_path(coefficient(250,60)),
              'Signed wait':limit(signed),
              'Final one clip':np.array(replay(live_strategy(),bars)).reshape(N,12),
              'Final two clips':np.array(replay(live_strategy(),bars,clips=2)).reshape(N,12)}
    print('Hourly SR full, 2020-24, 2025, 2026, 2025-26, last170, 2024-26 paired difference CI')
    m=year>=2024
    orig=resample(exact_pnl(actual,m))
    for label,z in upgrades.items():
        diff=resample(exact_pnl(z,m))-orig
        print(label,np.round([sharpe(exact_pnl(z,g)) for g in [year>=2019,(year>=2020)&(year<=2024),
               year==2025,year==2026,recent,np.arange(N)>=N-170]],5),np.quantile(diff,[.025,.975]).round(5))
    for m in [year>=2019,recent,year==2026]:
        print('Increment net USD assuming 2 timely clips',
              round(1e6*(np.prod(1+exact_pnl(raw,m))-np.prod(1+exact_pnl(actual,m))),2))
    print('Non Tue/Wed production days, last 170',np.unique(actual[-170:][~(tu|we)[-170:],0],return_counts=True))


def dynamic_beta(x,y,half):
    decay=.5**(1/half)
    def sums(a):
        z=lfilter([1],[1,-decay],a,axis=1)
        z[:,250:]-=decay**250*z[:,:-250]
        return z[:,249:-1]
    return np.clip(sums(x*y)/(sums(x*x)+3),-90,90)


def scenarios(B=1200, compare_filters=False, weighted=False):
    # A conditional stress test, no external market data. Same historical
    # Monday-start two-week blocks for every strategy and assumption.
    rng=np.random.default_rng(1212)
    options=np.where((dow==0)&(np.arange(N)+9<N)&(year>=2020))[0]
    ids=(rng.choice(options,(B,17))[:,:,None]+np.arange(10)).reshape(B,170)
    hist_y=lr.sum(axis=1)-weekday_effect
    # Remove estimated yearly production component before injecting a scenario.
    weights=lr.std(axis=0)**2 if weighted else np.ones(12)
    weights/=weights.sum()
    residual=lr.copy()
    for y in range(2020,2027):
        g=year==y
        slope=np.polyfit(factor[g],hist_y[g],1)[0]
        residual[g]-=slope*factor[g,None]*weights
    x=factor[ids]
    hh=analyst[ids]
    warm_x=np.column_stack([np.broadcast_to(factor[-250:],(B,250)),x])
    warm_y=np.broadcast_to(hist_y[-250:],(B,250))
    starting_variance=lfilter([.22],[1,-.78],((lr/HOUR_SIGMA)**2).mean(axis=1),zi=[.78])[0][-1]
    print('Scenario | model | mean SR | 10th percentile | paired mean diff vs original | MC SE')
    cases=[('inverted',-45),('dead',0),('mild',40),('full',75),
                        ('flip',np.where(np.arange(170)<85,-45,45))]
    if compare_filters:
        cases.extend([('gradual',np.linspace(-45,45,170)),('stronger',-75),
                      ('alternating',np.where((np.arange(170)//30)%2,-45,45))])
    for label,slope in cases:
        moves=residual[ids]+(x*slope)[:,:,None]*weights
        prices=cl[-1,-1]*np.exp(np.cumsum(moves.reshape(B,-1)/1e4,axis=1))
        opens=np.column_stack([np.full(B,cl[-1,-1]),prices[:,:-1]])
        realized=((moves/HOUR_SIGMA)**2).mean(axis=2)
        var=lfilter([.22],[1,-.78],realized,axis=1,zi=np.full((B,1),.78*starting_variance))[0]
        mult=np.clip(.35+.65*np.column_stack([np.full(B,starting_variance),var[:,:-1]]),.65,1.50)
        yy=np.column_stack([warm_y,moves.sum(axis=2)-weekday_effect[ids]])
        betas={k:dynamic_beta(warm_x,yy,k) for k in [40,60,120]}
        if compare_filters:
            from forensic import grid_forecast
            betas['HMM']=grid_forecast(x,yy[:,250:])
            if label=='full':
                for key in [120,60,'HMM']:
                    estimates=betas[key]
                    crossing=np.where((estimates>0).any(axis=1),(estimates>0).argmax(axis=1),170)
                    print('Positive crossover in days',key,np.quantile(crossing,[.1,.5,.9]))
        def run(half=120,adj=True,second=False,shrink=1,wed_open=False):
            pred=betas[half]*x*shrink
            unit=23*(mult if adj else np.ones_like(pred))
            mean=pred+tu[ids]*np.where(supply[ids],30,-120)
            goals=np.repeat(np.rint(np.sign(mean)*np.maximum(abs(mean)-5,0)/unit)[:,:,None],12,axis=2)
            wed=we[ids]
            for k in hour:
                post=pred[wed]-240/np.maximum(1,20-hh[wed])-40*(k==19)
                quiet=.2/(.2+.8*(19-k)/11)
                before=np.maximum(pred[wed]+min(60,100*quiet)-10,0)*(k>=9)
                goals[:,:,k-8][wed]=np.where(hh[wed]<=k,np.rint(post/unit[wed]),
                                             np.minimum(2,np.rint(before/unit[wed])))
            if wed_open:
                goals[:,:,0][wed]=np.rint(np.sign(pred[wed])*np.maximum(abs(pred[wed])-5,0)/unit[wed])
            a=np.clip(goals.reshape(B,-1),-5,5)
            a[:,0]=0
            if not second:
                for i in np.flatnonzero((abs(np.diff(a,axis=1))>5).any(axis=0))+1:
                    a[:,i]=a[:,i-1]+np.clip(a[:,i]-a[:,i-1],-5,5)
            changes=abs(np.diff(a,axis=1,prepend=0))
            assert changes.max()<=(10 if second else 5)
            out=25*(a*(prices-opens)-changes*.00025*opens)
            out[:,-1]-=abs(a[:,-1])*prices[:,-1]*25*.00025
            eq=1e6+out.cumsum(axis=1)-out
            assert (abs(a)*opens*25<=eq).all()
            return sr(out/eq)
        original=run()
        results={'original':original,'weekdays':run(shrink=0),'half beta':run(shrink=.5),
                 'no variance':run(adj=False),'HL40':run(40),'HL60':run(60),
                 '2 clips':run(second=True),'HL60 + 2 clips':run(60,second=True),
                 'Final one clip':run(60,wed_open=True),
                 'Final two clips':run(60,wed_open=True,second=True)}
        if compare_filters:
            results={'original':original,'deployed':results['Final two clips'],
                     'weekday':run(60,False,True,0,True),
                     'plain60':run(60,False,True,1,True),
                     'HMM':run('HMM',False,True,1,True)}
            delta=results['HMM']-results['deployed']
            print('HMM vs deployed',label,'mean, 10-90, win fraction',
                  np.round([delta.mean(),*np.quantile(delta,[.1,.9]),(delta>0).mean()],5))
        for name,vals in results.items():
            delta=vals-original
            print(label,name,np.round([vals.mean(),np.quantile(vals,.1),delta.mean(),
                                        delta.std()/B**.5],5),flush=True)


if __name__=='__main__':
    history_check()
    scenarios()
