"""Additional challenge 15 research. Only the three folder CSVs feed these experiments.
Each w[t] is the desired number of lots at t's open. All feature calculations are causal.
"""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from threadpoolctl import threadpool_limits
from interactions15 import (n,d,h,o,c,r,rd,D,N,H,ix,hr,days,month,year,wd,mon,tue,thu,fri,
    eod,short,weights,prev,move,fee,bars,active,rolling,score,week,rms,post,pre,summary)

ROOT=Path(__file__).resolve().parent
base=np.clip(weights()+short,-5,5)
Y=year.repeat(12)
W=wd.repeat(12)
names=['Mon','Tue','Wed','Thu','Fri']
train=(Y>=2021)&(Y<=2023)
valid=Y==2024
later=Y>=2025
allbars=Y>=2021
spans={'early':train,'check':valid,'late':later,'all':allbars}
logr=np.log1p(r)
oo=o[::12]
mid=o.reshape(-1,12)
intraday=o/oo.repeat(12)-1

def shift(x,k=1,fill=0.):
    return np.r_[np.full(k,fill),x[:-k]]

def roll(x,k,op='sum'):
    return getattr(pd.Series(x).rolling(k,min_periods=k),op)().fillna(0).to_numpy()

def carry(t,direction,k):
    """Hold from entry for k bars. The latest trigger replaces the previous one."""
    idx=np.full(N,-1,dtype=int)
    idx[t]=t
    latest=np.maximum.accumulate(idx)
    return np.where((latest>=0)&(ix-latest<k),direction[latest],0.)

def features():
    # Fixed schedules benchmark the family search against established effects.
    windows={'open':hr==0,'AM':hr<6,'PM':hr>=6,'close':hr==11,'day':hr>=0}
    for j,name in enumerate(names):
        for label,z in windows.items():
            yield 'clock',name+' '+label,(W==j)&z
        for label,z in [('H1',month<7),('H2',month>=7),('start',d.date.dt.day.to_numpy()<=7),
                        ('end',d.date.dt.day.to_numpy()>=24)]:
            yield 'season',name+' '+label,(W==j)&z.repeat(12)
        # Separate the last hour from the rest of a day. Only use the completed prefix.
        for cut in (1,3,6,9,11):
            drift=mid[:,cut]/oo-1
            breadth=np.sign(r.reshape(-1,12)[:,:cut]).sum(axis=1)
            for text,x in [('drift',drift),('votes',breadth)]:
                if text=='votes' and cut==1:
                    continue
                yield 'prefix',f'{name} {8+cut:02}h {text}',(W==j)*(hr>=cut)*np.sign(x).repeat(12)
        # Slow trend, previous-day tail, previous week and price acceleration.
        for lag in [1,2,5,10,20]:
            x=oo/shift(oo,lag,np.nan)-1
            yield 'trend',f'{name} {lag}d', (W==j)*np.nan_to_num(np.sign(x)).repeat(12)
        for lag in [1,3,6,12]:
            x=move(lag)[::12]
            yield 'gap',f'{name} open vs {lag}h',(W==j)*(hr==0)*np.nan_to_num(np.sign(x)).repeat(12)
        for label,x in [('same weekday',shift(rd,5)),('surprise',prev-shift(roll(rd,5),2)/5),
             ('prior breadth',shift(roll(np.sign(rd),5))),('last close',shift(r[11::12])),
             ('prior PM',shift(c[11::12]/mid[:,6]-1)),('prior AM',shift(mid[:,6]/oo-1)),
             ('trend change',shift(roll(rd,5))-shift(roll(rd,5),6))]:
            yield 'shape',name+' '+label,(W==j)*np.nan_to_num(np.sign(x)).repeat(12)
        for text,cond in [('low RMS',rms<=.004),('high RMS',rms>.004),('after up',prev>0),
                          ('after down',prev<0),('prev tail',abs(prev)>rms*np.sqrt(12)),
                          ('prev quiet',abs(prev)<rms*np.sqrt(12)/2)]:
            yield 'state',name+' '+text,(W==j)*cond.repeat(12)
    # Freshness, recent same-category disagreement, and surrounding-news breadth.
    intensity=np.bincount(n.bar,minlength=N)[:N]
    every=np.zeros(N)
    for cat in sorted(n.category.unique()):
        frame=n[n.category==cat]
        direction=np.where(frame.sentiment=='positive',1.,-1.)
        signed=np.bincount(frame.bar,direction,minlength=N)[:N]
        every+=np.sign(signed)
        weighted=np.bincount(frame.bar,direction*frame.strength,minlength=N)[:N]
        present=np.bincount(frame.bar,minlength=N)[:N]
        repeat=shift(roll(present,12))>0
        echo=shift(roll(signed,12))*signed
        for label,sel in [('fresh',~repeat),('repeat',repeat),('confirm',echo>0),('conflict',echo<0),
                    ('strong',abs(weighted)>=.6),('weak',abs(weighted)<.4),
                    ('contra5d',signed*pre<0),('with5d',signed*pre>0),
                    ('contra6h',signed*move(6)<0),('with6h',signed*move(6)>0),
                    ('alone',intensity==1),('crowded',intensity>=3)]:
            t=ix[sel&(signed!=0)]
            for k in (3,12):
                yield 'news',f'{cat} {label} {k}h',carry(t,np.sign(signed),k)
    for k in (1,3,6,12):
        breadth=every if k==1 else roll(every,k)
        stories=intensity if k==1 else roll(intensity,k)
        for threshold in [2,3,4]:
            t=ix[abs(breadth)>=threshold]
            for hold in (3,12):
                yield 'breadth',f'net {threshold} in {k}h hold {hold}',carry(t,np.sign(breadth),hold)
        for mode,active0 in [('empty',stories==0),('busy',stories>=2*k)]:
            t=ix[active0&(abs(move(k))>.004*np.sqrt(k))]
            for hold in (3,12):
                yield 'reaction',f'{mode} shock {k}h hold {hold}',carry(t,np.nan_to_num(np.sign(move(k))),hold)
    # Price-only signals. Volatility and shock denominators end before the move.
    for L in [1,3,6,12,24,60]:
        pastvol=np.sqrt(shift(roll(logr**2,60),L+1)/60)
        x=np.nan_to_num(move(L))
        for mult in (1,2):
            shock=(pastvol>0)&(abs(x)>pastvol*np.sqrt(L)*mult)
            for hold in (3,12):
                yield 'shock',f'{mult} sigma {L}h hold {hold}',carry(ix[shock],np.sign(x),hold)
        for k in (20,60,120):
            # Use the prior L-bar direction to score one-hour paper returns.
            # The final score uses only closed bars.
            paper=shift(np.sign(x))*r
            selector=np.sign(shift(roll(paper,12*k)))
            yield 'adaptive',f'{L}h by {k}d',selector*np.sign(x)
    # Order and combination features on the existing pair, including post-close decay.
    for cat in ('INVENTORIES','TRADE_POLICY'):
        t=n.loc[n.category.eq(cat)&n.sentiment.eq('positive')&n.timestamp.dt.hour.between(8,11),'bar'].to_numpy()
        seen=np.maximum.accumulate(np.where(np.isin(ix,t),ix,-12))
        seen=(seen//12==ix//12)
        yield 'sequence',cat+' pending',seen*(hr<4)*(eod==0)
    pairday=eod[11::12]
    for k in (1,2,5):
        for count in (1,3,6,12):
            yield 'sequence',f'pair lag {k}d first {count}h',shift(pairday,k).repeat(12)*(hr<count)
    for cut in (1,3,6,9,11):
        drift=mid[:,cut]/oo-1
        z=(hr>=cut)
        for text,known in [('pair',eod>0),('other',eod==0),('no Thu',W!=3)]:
            yield 'prefix',f'{text} {cut}h trend',z*known*np.sign(drift).repeat(12)

def simulate(w,mask,rate=fee,lag=0):
    """Reset equity and open flat at each test boundary, liquidate on last close."""
    i,j=np.flatnonzero(mask)[[0,-1]]
    assert j-i+1==mask.sum()
    a=o[i:j+1]
    b=c[i:j+1]
    pos=w[i:j+1].astype(float).copy()
    pos[0]=0
    if lag: pos=shift(pos,lag)
    assert np.abs(pos).max()<=5 and np.max(abs(np.diff(pos)))<=10
    qty=np.abs(np.diff(pos,prepend=0))
    gross=25*pos*(b-a)
    charges=25*qty*rate*a
    charges[-1]+=25*abs(pos[-1])*rate*b[-1]
    eq=1e6+np.r_[0,np.cumsum(gross-charges)]
    assert np.all(abs(pos)*a*25*(1+rate)<=eq[:-1])
    x=(gross-charges)/eq[:-1]
    closes=int(np.sum((pos[:-1]!=0)&(pos[:-1]*pos[1:]<=0))+(pos[-1]!=0))
    return dict(sr=score(x) if x.std() else 0.,net=100*(eq[-1]/1e6-1),trades=closes,
                gross=gross,cost=charges,ret=x,dd=100*np.max(1-eq/np.maximum.accumulate(eq)))

def combined(u):
    return np.clip(base+u,-5,5)

def gather():
    output=[]
    panel={}
    blocks={key:[] for key in spans}
    refs={key:simulate(base,m)['sr'] for key,m in spans.items()}
    for group,name,v in features():
        v=v.astype(float)
        assert np.isfinite(v).all() and np.max(abs(v))<=1
        assert name not in panel
        if simulate(v,train)['trades']<25:
            continue
        # Freeze direction using 2021-23 only. No later performance filters.
        direction=1 if simulate(v,train)['gross'].sum()>=0 else -1
        u=v*direction
        panel[name]=u
        row={'group':group,'name':name,'dir':direction}
        for key,m in spans.items():
            data=simulate(u,m)
            row[key]=data['sr']
            row[key+'_trades']=data['trades']
            row[key+'_add']=simulate(combined(u),m)['sr']-refs[key]
            # Weekly gross cash flow. Keep costs out of this two-sided association test.
            blocks[key].append(np.bincount(week[m]-week[m].min(),data['gross']))
        output.append(row)
    table=pd.DataFrame(output).set_index('name')
    return table,panel,blocks

def nulls(table,blocks):
    rng=np.random.default_rng(1537)
    for key,v in blocks.items():
        g=np.array(v).T
        norm=np.linalg.norm(g,axis=0)
        z=g/np.where(norm>0,norm,1)
        obs=z.sum(0)
        count=np.zeros_like(obs)
        mx=np.zeros_like(obs)
        for _ in range(10):
            sample=np.abs(rng.choice([-1.,1.],(1000,len(g)))@z)
            count+=(sample>=abs(obs)-1e-10).sum(axis=0)
            mx+=(sample.max(axis=1)[:,None]>=abs(obs)-1e-10).sum(axis=0)
        table[key+'_z']=obs
        table[key+'_p']=(1+count)/10001
        table[key+'_BH']=false_discovery_control(table[key+'_p'].to_numpy())
        table[key+'_FWER']=(1+mx)/10001

def display(table):
    cols=['group','dir','early','check','late','all','late_add','all_add','all_BH','all_FWER']
    print('Families',table.groupby('group').size().to_dict(),len(table))
    print('Top early association and later outcomes')
    print(table.nlargest(12,'early_z')[cols].round(3).to_string())
    print('Best one from each family by early incremental SR')
    print(table.loc[table.groupby('group').early_add.idxmax(),cols].round(3).to_string())
    print('Exploratory survivors with positive standalone and incremental numbers all three eras')
    q=table[(table[['early','check','late','early_add','check_add','late_add']]>0).all(axis=1)]
    print(len(q),'rows. Ranked here by full association for description only.')
    print(q.nlargest(14,'all_z')[cols].round(3).to_string())
    print('Full-family adjusted p<.05')
    print(table[table.all_FWER<.05][cols].round(4).to_string())

if __name__=='__main__':
    with threadpool_limits(limits=1):
        table,panel,blocks=gather()
        nulls(table,blocks)
        table.to_csv(ROOT/'feature_screen.csv',float_format='%.7g')
        display(table)
