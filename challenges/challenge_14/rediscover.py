"""Repeat the same calendar and one-bar screen using data strictly before each test year."""
import numpy as np
import pandas as pd
from audit import N, R, C, P, year, weekday, I, hour, edge, ROOT
from validation import fixed_series,path


def choose(cutoff):
    intraday=(C[11::12]/P[1::12]-1)*1e4
    calendar=[]
    pulse=[]
    for (cat,window,sign),z in N.groupby(['category','window','sentiment']):
        event=np.isin(I,z.i)
        if window=='intraday':
            t=edge(R[event&(year<cutoff)])[1]
            pulse.append((abs(t),t,cat,sign,event))
            continue
        for wd in range(5):
            train=(year<cutoff)&(weekday==wd)&(hour==8)
            mark=event[train]
            a,b=intraday[train[::12]][~mark],intraday[train[::12]][mark]
            if min(len(a),len(b))<8:
                continue
            t=(a.mean()-b.mean())/np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b))
            calendar.append((abs(t),t,cat,window,sign,wd,event))
    return max(calendar,key=lambda v:v[0]),max(pulse,key=lambda v:v[0])


def evaluate():
    out=[]
    for y in range(2022,2027):
        (_,tc,cat,win,sign,wd,event),(_,tp,cat2,sign2,pulse)=choose(y)
        test=year==y
        daily=np.repeat(event[::12],12)
        ix=(test&(weekday==wd)&(hour==8))
        returns=((C[11::12]/P[1::12]-1)*1e4)[ix[::12]]
        flag=event[ix]
        gap=returns[~flag].mean()-returns[flag].mean() if 0<flag.sum()<len(flag) else np.nan
        # Simple integer allocation, before the dynamic sizing and with only the 9-19 calendar hours.
        pos=(weekday==wd)*(hour>=9)*np.where(daily,-1,3)*np.sign(tc)+2*pulse*np.sign(tp)
        idx=np.flatnonzero(test)
        start,end=idx[0],idx[-1]+1
        result=path(fixed_series(pos)(start,end),start,end)
        out.append(dict(year=y,calendar=f'{cat} {win} {sign}',wd=wd,train_t=tc,
                        spread=gap,pulse=f'{cat2} {sign2}',macro_t=tp,pulse_bp=R[test&pulse].mean(),**result))
    table=pd.DataFrame(out)
    table.to_csv(ROOT/'rediscovery.csv',index=False,float_format='%.7g')
    print(table.round(4).to_string(index=False))


if __name__=='__main__':
    evaluate()
