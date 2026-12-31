"""Costs, start dates, calendar placebos and parameter choices in the suggested momentum rules."""
from audit import *
from validation import bb_signal, common, fixed_series, live_series, path, clip_targets


def price_checks():
    cases=common()
    idx=(year>=2024)
    lag=shift(R)
    mask=(abs(lag)>50)&idx
    print('1-bar after 50 bp, n/mean/t',int(mask.sum()),edge(R[mask]*np.sign(lag[mask])))
    for ddof in [0,1]:
        sig=bb_signal(exit_mean=False,ddof=ddof)
        for years in [(2020,2023),(2024,2026)]:
            ok=(year>=years[0])&(year<=years[1])
            gross=R*sig
            fees=2.5*abs(sig-shift(sig))
            net=(gross-fees)[ok]
            print('BB',ddof,years,'annualized gross/net',np.round(
                [gross[ok].mean()/gross[ok].std()*np.sqrt(3024),net.mean()/net.std()*np.sqrt(3024)],4))
    fam=Family()
    for k in (6,12,18,24,30,36,42,48,54,60,72,96,120,168,240):
        for cutoff in (1.5,1.75,2.,2.25,2.5):
            for ddof in (0,1):
                for exit_mean in (False, True):
                    s=bb_signal(k,cutoff,exit_mean,ddof)
                    fam.add(f'BB {k} {cutoff} ddof={ddof} meanexit={exit_mean}',s*idx*Y)
    for threshold in [10,20,30,40,50,60,70,80,90,100]:
        for duration in (1,2,3,6,12):
            s=np.sign(lag)*(abs(lag)>threshold)
            fam.add(f'lag1 above {threshold} hold {duration}',s*idx*forward(Y,duration))
    tf=fam.test('technical_tests')
    print(tf[tf.test=='BB 48 2.0 ddof=1 meanexit=False'])
    # Test increment to the deployed rule with the same turnover and five-lot guard.
    for first,last in ((2020,2023),(2024,2025),(2026,2026),(2024,2026)):
        chosen=np.flatnonzero((year>=first)&(year<=last))
        a,b=chosen[0],chosen[-1]+1
        base=live(a,b)
        rules={'bot':base,'+BB48':base+cases['BB48 sample'][a:b],'+lag50':base+cases['Lag >50'][a:b],
               'extend profitable macro after 50':base+np.where(
               (lag[a:b]>50)&(shift(M.astype(int))[a:b]>0)&(base==0),shift(base),0)}
        for name,pos in rules.items():
            pos[0]=0
            m=path(clip_targets(pos),a,b)
            print(first,last,name, 'sr %.4f ret %+.2f trades %d'%(m['sr'],m['ret'],m['trades']))


def news_checks():
    print('Original total and separate templates',len(NEWS),NEWS.headline.nunique())
    cond=G&~A&~B&daily(J)
    intraday=(D.close.values/H.open.values[1::12]-1)*1e4
    print('49 day 9-19 gross',edge(intraday[cond[::12]]))
    # The full-day presence of J is unavailable at 09. Only apply the trade after J arrives.
    print('49 day tradable',edge((R*J_SO_FAR).reshape(-1,12).sum(1)[cond[::12]]))
    for mask in (G,~G):
        for wd in (T,~T):
            sel=(wd&mask)[::12]
            print('flag',mask is G,'Tue',wd is T,int(sel.sum()),'9-19',edge(intraday[sel]),'8',edge(R[::12][sel]))
    # family of 4-flag rules conditional on observed history, across calendar days and technical contexts
    fam=Family()
    for lookback in (1,3,5,10,20):
        lag=np.repeat(D.open.pct_change(lookback).fillna(0).to_numpy(),12)
        for label,mask in [('A',A),('G',G),('B',B),('J so far',J_SO_FAR)]:
            for occurs in (True,False):
                for up in (True,False):
                    for start in (8,9,14):
                        c=(mask==occurs)&((lag>0)==up)&(hour>=start)
                        fam.add(f'{label} {occurs} trend {lookback} up={up} start {start}',c*Y)
    for left,right in combinations(dict(A=A,G=G,B=B,J=J_SO_FAR).items(),2):
        for lag in (0,1,2,3,4,5):
            f=left[1].astype(int)
            g=shift((right[1] if lag==0 or right[0]!='J' else daily(J)).astype(int),12*lag)
            for a,b in product([0,1],repeat=2):
                for dow in [-1,0,1,2,3,4]:
                    mask=(f==a)&(g==b)&((weekday==dow) if dow>=0 else True)
                    fam.add(f'{left[0]}={a} {right[0]}={b} lag={lag} wd={dow}',mask*Y)
    fam.test('geo_interactions')


if __name__=='__main__':
    live=live_series()
    price_checks()
    news_checks()
