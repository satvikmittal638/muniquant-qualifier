"""Matched strategy comparison on hypothetical resampled challenge 10 paths."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from backtest import (HERE, LOT, FEE, CAPITAL, LIVE, CORE, R, O, C, HOUR, YEAR, EP, EN, ND,
                      SHORT, NOON, simulate, windows, lag)
from extensions import FOUR, THREE, AFTER, PAST, SIMPLE, SIG, RECENT, CUT, ENERGY, hold2
from diagnostics import bootstrap

SCENARIOS=['unchanged','half','lost_day60','lost_day0','early_means']
WEIGHTS=np.array([.5,.2,.1,.15,.05])


def skip(fast):
    return -hold2((THREE&~FOUR).astype(int)+2*(FOUR&fast))


def historical():
    z4=(O/lag(O,4,np.nan)-1)*1e4/(2*SIG)
    fast=FOUR&(PAST>=60)
    slow=FOUR&~fast
    print('Welch difference',slow.sum(),fast.sum(),-AFTER[slow].mean(),-AFTER[fast].mean(),
          ttest_ind(-AFTER[fast],-AFTER[slow],equal_var=False))
    print('4-bar gain vs short profit',np.corrcoef((O/lag(O,4,np.nan))[FOUR],-AFTER[FOUR])[0,1])
    c=skip(PAST>=60)
    z=skip(z4>=1.1)
    paths={'Connected':LIVE,'Skip slow':ENERGY+NOON+c,'Volatility rule':ENERGY+NOON+z,
           'Original':CORE,'Flat no noon':ENERGY+SHORT,'Skip no noon':ENERGY+c,
           'Volatility no noon':ENERGY+z,'Skip solo':c,'Volatility solo':z}
    for name,en in adaptive(SIMPLE[None,:],ENERGY[None,:]).items():
        paths['Connected '+name]=LIVE-ENERGY+en[0]
        paths['Volatility no noon '+name]=z+en[0]
    print('Historical comparison. Rolling P10 for online rules retains past estimator state.')
    rows=[]
    for name,p in paths.items():
        row=dict(name=name)
        for label,a,b in [('all',0,None),('since21',72,None),('early',72,RECENT),('since24',RECENT,None),
                          ('since25',CUT,None),('year26',len(R)-3072,None),('last170',len(R)-2040,None)]:
            row[label]=simulate(p,a,b).sharpe
        row.update(doubled=simulate(p,CUT,fee=2*FEE).sharpe,delayed=simulate(p,CUT,delay=1).sharpe,
                   p10=windows(p,CUT//12).sharpe.quantile(.1))
        rows.append(row)
    table=pd.DataFrame(rows)
    print(table.round(5).to_string(index=False))
    table.to_csv(HERE/'challengers.csv',index=False,float_format='%.6f')
    for a in (0,RECENT,CUT):
        b=bootstrap([simulate(p,a).returns for p in list(paths.values())[:3]])
        print(a,'95% change vs connected, paired ten-day blocks',
              np.round(np.quantile(b-b[:,:1],[.025,.5,.975],axis=0),5))
    changed=paths['Skip slow']!=LIVE
    print('Different target bars',changed.sum(),changed[CUT:].sum())
    assert np.all(paths['Skip slow'][changed]-LIVE[changed]==1)
    print('Slow fourths already held on the next bar',sum(slow&~changed),'of',sum(slow))
    for yr in range(2021,2027):
        g=changed&(YEAR==yr)
        print(yr,'targets changed, mean of changed bars',g.sum(),round(SIMPLE[g].mean(),2))
    print('Changed bars mean and naive SE',SIMPLE[changed].mean(),SIMPLE[changed].std()/np.sqrt(changed.sum()))
    start=72
    check=timed_signals(SIMPLE[None,start:],SIMPLE[start-24:start])
    for a,b in zip(check,[LIVE-ENERGY-NOON,c,z,NOON]):
        np.testing.assert_array_equal(a[0],b[start:])
    for t in [.75,.9,1,1.1,1.25,1.4,1.5]:
        p=skip(z4>=t)
        print('z4',t,'solo / with noon and news 2025 onward',
              round(simulate(p,CUT).sharpe,5),round(simulate(p+ENERGY+NOON,CUT).sharpe,5))


def shift(a,k):
    out=np.roll(a,k,axis=1)
    out[:,:k]=0
    return out


def rolling(a,k):
    x=np.cumsum(a,axis=1,dtype=float)
    return x-shift(x,k)


def timed_signals(r,warm=SIMPLE[-24:]):
    # Inputs are the synthetic bar returns after any intervention. Rebuild
    # each streak from completed bars, including the price impact of the shock.
    hour=np.arange(r.shape[1])%12
    past3=shift(rolling(np.sign(r),3),1)
    past4=shift(rolling(np.sign(r),4),1)
    up=(past3==3)&(hour>=3)&(hour<=10)
    fourth=(past4==4)&(hour>=4)&(hour<=10)
    noon=np.where((hour==4)&(abs(past3)==3),-np.sign(past3),0).astype(np.int8)
    noon=noon+shift(noon,1)+shift(noon,2)
    log=np.log1p(r/1e4)
    move=shift(np.expm1(rolling(log,3))*1e4,1)
    move4=shift(np.expm1(rolling(log,4))*1e4,1)
    # For the first day's warm-up use only the last 24 historical observations.
    x=np.c_[np.broadcast_to(warm,(len(r),24)),r]
    vol=np.sqrt(np.maximum(0,(rolling(x*x,24)-rolling(x,24)**2/24)/23))[:,23:-1]
    fast=move>=60
    def hold(a):
        return np.maximum(a,shift(a,1))
    one=hold(up.astype(np.int8))
    current=-one-hold((fourth&fast).astype(np.int8))
    third=(up&~fourth).astype(np.int8)
    absolute=-hold(third+2*(fourth&fast).astype(np.int8))
    scaled=-hold(third+2*(fourth&(move4>=2.2*vol)).astype(np.int8))
    return current,absolute,scaled,noon


def adaptive(r,energy):
    # Observe every eligible energy event, including when at zero exposure.
    # Compute the target before incorporating the return on the new bar.
    ii,jj=np.nonzero(energy)
    n=np.bincount(ii,minlength=len(r))
    k=np.arange(len(ii))-np.repeat(n.cumsum()-n,n)
    outcomes=np.zeros((len(r),int(n.max())))
    outcomes[ii,k]=r[ii,jj]-5
    cum=np.cumsum(outcomes,axis=1)
    dd=np.maximum.accumulate(np.maximum(cum,0),axis=1)-cum
    prior=shift(np.maximum.accumulate(dd,axis=1),1)[ii,k]
    cut=np.zeros_like(energy)
    cut[ii,jj]=np.where(prior>=250,0,np.where(prior>=150,jj%12==0,energy[ii,jj]))
    result={'DD':cut}
    for span in (20,60):
        avg=np.full(len(r),6.)
        scales=np.empty_like(outcomes)
        for j in range(scales.shape[1]):
            scales[:,j]=np.clip(avg/5,0,1)
            avg+=2/(span+1)*(outcomes[:,j]-avg)
        a=np.zeros_like(energy)
        a[ii,jj]=np.rint(energy[ii,jj]*scales[ii,k]).astype(int)
        result[f'EWMA{span}']=a
    return result


def replay(p,o,c):
    change=p-shift(p,1)
    assert abs(change).max()<=5
    pnl=LOT*(p*(c-o)-abs(change)*o*FEE)
    pnl[:,-1]-=abs(p[:,-1])*c[:,-1]*LOT*FEE
    eq=CAPITAL+shift(pnl.cumsum(1),1)
    assert np.all(abs(p)*o*LOT*(1+FEE)<=eq)
    ret=pnl/eq
    return ret.mean(1)/ret.std(1)


def simulate_batch(indices,scenario):
    energy=ENERGY[indices].astype(np.int8)
    energy[:,0]=0
    r=SIMPLE[indices].copy()
    for weight in [1,3]:
        recent=SIMPLE[(ENERGY==weight)&(YEAR>=2024)].mean()
        early=SIMPLE[(ENERGY==weight)&(YEAR>=2021)&(YEAR<=2023)].mean()
        change={'unchanged':0,'half':-.5*recent,'lost_day60':-recent,
                'lost_day0':-recent,'early_means':early-recent}[scenario]
        mask=energy==weight
        if scenario=='lost_day60':
            mask[:,:720]=False
        r[mask]+=change
    c=C[-1]*np.cumprod(1+r/1e4,axis=1)
    o=shift(c,1)
    o[:,0]=C[-1]
    current,absolute,scaled,noon=timed_signals(r)
    adapt=adaptive(r,energy)
    negative=EN[indices].astype(np.int8)
    negative[:,0]=0
    flat=-(current<0).astype(np.int8)
    targets={'Original':flat+3*(energy>0)+negative,'Flat no noon':flat+energy,
             'Connected':current+noon+energy,'Skip slow':absolute+noon+energy,
             'Volatility':scaled+noon+energy,'Skip no noon':absolute+energy,
             'Volatility no noon':scaled+energy}
    for label,en in adapt.items():
        targets['Skip slow '+label]=absolute+noon+en
        targets['Connected '+label]=current+noon+en
        targets['Volatility no noon '+label]=scaled+en
    return pd.DataFrame({key:replay(p,o,c) for key,p in targets.items()})


def scenarios(count=1000):
    rng=np.random.default_rng(1010)
    start=rng.integers(RECENT//12,ND-9,(count,17))
    ids=(start[:,:,None]*12+np.arange(120)).reshape(count,-1)
    print('Energy bars per 170 days',np.quantile(EP[ids[:,1:]].sum(1),[.1,.5,.9]))
    rows=[]
    for scenario in SCENARIOS:
        out=pd.concat([simulate_batch(z,scenario) for z in np.array_split(ids,10)],ignore_index=True)
        for key in out.columns:
            rows.append(dict(scenario=scenario,strategy=key,mean=out[key].mean(),
                        p10=out[key].quantile(.1),positive=(out[key]>0).mean(),
                        beat_connected=(out[key]>out.Connected).mean()))
    data=pd.DataFrame(rows)
    data.to_csv(HERE/'scenarios.csv',index=False,float_format='%.6f')
    m=data.pivot(index='strategy',columns='scenario',values='mean')[SCENARIOS]
    m['weighted']=m.to_numpy()@WEIGHTS
    print(m.round(5).to_string())
    # Reinitialise all online rules at the start of each 170-day replay.
    records=[]
    omit=skip(PAST>=60)+NOON
    for batch in np.array_split(np.arange(ND-169),16):
        ix=batch[:,None]*12+np.arange(2040)
        en=ENERGY[ix].copy()
        en[:,0]=0
        base=(LIVE-ENERGY)[ix]
        groups={'Connected':base+en,'Skip slow':omit[ix]+en}
        for label,x in adaptive(SIMPLE[ix],en).items():
            groups['Connected '+label]=base+x
            groups['Skip slow '+label]=omit[ix]+x
        table=pd.DataFrame({key:replay(p,O[ix],C[ix]) for key,p in groups.items()},index=batch)
        for j in [0,-1]:
            assert np.isclose(table.Connected.iloc[j],simulate(LIVE,12*batch[j],12*batch[j]+2040).sharpe)
        records.append(table)
    win=pd.concat(records)
    for year in [2021,2024,2025]:
        sample=win[YEAR[win.index*12]>=year]
        print('170d reset at each start from',year,'n',len(sample))
        print(pd.DataFrame({'p10':sample.quantile(.1),'median':sample.median(),
             'mean':sample.mean(),'beat_connected':sample.gt(sample.Connected,axis=0).mean()}).round(5))
    print('Latest reset',win.iloc[-1].round(5).to_dict())
    plot(win,m)
    print(data[data.scenario=='lost_day0'].round(4).to_string(index=False))


def plot(win,m):
    import os, tempfile
    from backtest import T,D
    with tempfile.TemporaryDirectory() as cache:
        os.environ.setdefault('MPLCONFIGDIR',cache)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.dates as dates
        fig,axes=plt.subplots(2,2,figsize=(13,8.3),layout='constrained')
        fig.set_constrained_layout_pads(w_pad=.2,h_pad=.2,wspace=.04,hspace=.04)
        ink='#123955'
        green='#008275'
        orange='#c14e29'
        plum='#7255af'
        fig.suptitle('Challenge 10    /    What changes when a trade is skipped?',fontsize=19,color=ink,weight='bold')
        for ax in axes.flat:
            ax.spines[['top','right','left']].set_visible(False)
            ax.tick_params(length=0,pad=7,colors=ink)
            ax.grid(axis='y',alpha=.25)
            ax.set_axisbelow(True)
        a,b,c,d=axes.flat
        def title(ax,text):
            ax.set_title(text,loc='left',pad=10,color=ink,fontsize=13,weight='bold')
        title(a,'A    Two-bar gross return on a new short')
        x=np.arange(6)
        for j,mask in enumerate([FOUR&(PAST<60),FOUR&(PAST>=60)]):
            y=[-AFTER[mask&(YEAR==yr)].mean() for yr in x+2021]
            a.bar(x+(j-.5)*.38,y,width=.37,color=[orange,green][j],
                  label=['Slow, under 60 bp','Fast, 60 bp or more'][j])
        a.set_xticks(x,x+2021)
        a.axhline(0,color=ink,linewidth=.8)
        a.set_ylabel('Basis points')
        a.legend(frameon=False,fontsize=9,loc='lower right')
        title(b,'B    Net benefit of skipping slow renewals')
        income=simulate(ENERGY+NOON+skip(PAST>=60)).returns
        original=simulate(LIVE).returns
        b.plot(T,(np.cumprod(1+income)-np.cumprod(1+original))*CAPITAL,c=ink)
        b.axhline(0,color=ink,linewidth=.8)
        b.set_ylabel('Difference in equity ($)')
        b.xaxis.set_major_formatter(dates.DateFormatter('%Y'))
        b.text(.02,.95,'126 hourly targets differ in six years',va='top',transform=b.transAxes,color=ink)
        title(c,'C    Historical 170-day windows, reset at each start')
        names=['Connected','Connected EWMA20','Connected DD']
        labels=['Fixed','EWMA 20','Drawdown switch']
        for k,key in enumerate(names[:2]):
            c.plot(D.index[win.index],win[key],c=[ink,orange][k],lw=1.4,label=labels[k])
        c.set_ylabel('Hourly Sharpe')
        c.set_xlabel('Start of overlapping window')
        c.xaxis.set_major_formatter(dates.DateFormatter('%Y'))
        c.legend(frameon=False,fontsize=9,loc='lower right')
        title(d,'D    Simulated 170-day paths by energy scenario')
        for k,key in enumerate(names):
            d.bar(np.arange(5)+(k-1)*.25,m.loc[key,SCENARIOS],width=.24,
                  color=[ink,orange,plum][k],label=labels[k])
        d.set_xticks(np.arange(5),['Persists','Halved','Lost on\nday 60','Lost on\nday 0','2021–23\nmeans'])
        d.set_ylabel('Mean hourly Sharpe')
        d.set_ylim(0,.065)
        d.legend(frameon=False,fontsize=9,ncol=3,loc='upper center')
        fig.savefig(HERE/'scenarios.png',dpi=155)
        plt.close(fig)


if __name__=='__main__':
    historical()
    scenarios()
