"""Would a trading rule selected on earlier observations pick these signals?"""
import numpy as np
import pandas as pd
from deep_check import strengths, N, CORE, DATES, BREAK, HERE, price, COST, LOT_T
from transitions import lag,trade

def universe():
    names={}
    for key,col in strengths.items():
        for cut in [.001,.60]:
            for k in range(1,6):
                names[f'{key} {cut} lag {k}']=(col.shift(k).to_numpy()>=cut).astype(int)
    for h in range(12):
        for cut in [0,25,40,50,60,75,100]:
            names[f'fade {h+8} {cut}']=-np.sign(lag[:,h])*(abs(lag[:,h])>cut)
    f=pd.DataFrame(names)
    f.loc[CORE]=0
    return f

def run():
    f=universe()
    keys=['PRODUCTION positive pre_open 0.6 lag 1','fade 19 50']
    start=1309
    buys=np.r_[price[0],price[11:-1:12]]
    sells=price[11::12]
    gross=LOT_T*(sells-buys)
    spread=COST*LOT_T*(buys+sells)
    data=f.to_numpy()
    ref=trade(start,N)[1]
    print('2026 baseline',ref)
    for name in keys:
        print('fixed one lot',name,trade(start,N,rule='schedule',forced=f[name].values)[1])
    records=[]
    for window in [65, N-start]:
        for family,columns in [('news',np.arange(540)),('price',np.arange(540,624)),('all',np.arange(624))]:
            policy=np.zeros(N)
            for j in range(start,N,window):
                end=min(j+window,N)
                idx=slice(BREAK,j-5)
                x=data[idx][:,columns]
                # Select direction on training only. Approximate isolated roundtrips
                # for ranking, then use the event-driven simulation in the test.
                side=np.sign(gross[idx]@x)
                returns=x*side*gross[idx,None]-np.abs(x)*spread[idx,None]
                support=np.count_nonzero(x,axis=0)
                score=returns.sum(0)/np.maximum(np.linalg.norm(returns,axis=0),1.e-8)
                score[support<15]=-np.inf
                top=np.argmax(score)
                choice=f.columns[columns[top]]
                policy[j:end]=data[j:end,columns[top]]*side[top]
                row=dict(window=window,family=family,start=str(DATES.iloc[j].date()),winner=choice,
                         direction=side[top],score=score[top],n_eligible=sum(np.isfinite(score)))
                for key,label in zip(keys,['rebound','fade']):
                    where=np.where(columns==f.columns.get_loc(key))[0]
                    if len(where):
                        s=score[where[0]]
                        row[label+'_rank']=1+sum(score>s) if np.isfinite(s) else 'insufficient'
                        row[label+'_side']=side[where[0]]
                records.append(row)
            m=trade(start,N,rule='schedule',forced=policy)[1]
            print('window',window,family,'SR, incremental P&L',round(m['sr'],5),round((m['net']-ref['net'])*1e6,2))
    report=pd.DataFrame(records)
    print(report.round(3).to_string(index=False))
    report.to_csv(HERE/'selection_folds.csv',index=False)
if __name__=='__main__':
    run()
