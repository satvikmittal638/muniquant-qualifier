"""Reconcile only this round's own simulated account with its actual fills.
No trading, no network. Session file written by collect.py.
"""
import json
from data13 import *
from pathlib import Path
import sys
sys.path.insert(0,str(BASE))
from my_bot import ROUND

def reconcile(data,finish=False):
    assert data['round']==ROUND
    account=data['account']
    ticks=pd.DataFrame(data['ticks']).sort_values('step')
    fill=pd.DataFrame(data['fills']).sort_values('step')
    close=ticks.mid.to_numpy(dtype=float)
    assert np.all(ticks.step.values==np.arange(len(close)))
    side=fill.side.map({'buy':1,'sell':-1})
    assert side.notna().all()
    fill['delta']=side*fill.qty
    fill['pos']=fill.delta.cumsum()
    fill['cash']=(-25*fill.delta*fill.price).cumsum()
    fill['equity']=1e6+fill.cash+fill.pos*25*fill.step.clip(upper=len(close)-1).map(ticks.mid)
    print(len(close),'bars',len(fill),'fills, last step',fill.step.max(),'final fill position',fill.pos.iloc[-1])
    print('server',account)
    if not finish:return
    assert len(close)==2040
    # The terminal liquidation may have index 2040 on some servers.
    assert fill.step.between(0,2040).all()
    fill['bar']=fill.step.clip(upper=len(close)-1)
    price=fill.bar.map(ticks.mid)
    fill['error']=fill.price-price*(1+side*.00025)
    assert max(abs(fill.error))<.03,fill[abs(fill.error)>=.03]
    print('maximum price error vs rounded mid plus spread',abs(fill.error).max())
    turnover=np.zeros(len(close))
    cash=np.zeros(len(close))
    np.add.at(turnover,fill.bar,fill.delta)
    np.add.at(cash,fill.bar,-25*fill.delta*fill.price)
    position=turnover.cumsum()
    eq=1e6+cash.cumsum()+position*close*25
    prior=np.r_[0,position[:-1]]
    assert position[-1]==account['position']==0
    assert np.isclose(eq[-1],account['equity'],atol=.02,rtol=0)
    realized=[]
    for _,f in fill.iterrows():
        prev=f.pos-f.delta
        if prev and prev*f.pos<=0:
            realized.append(f.cash+25*f.pos*f.price)
    outcomes=np.diff(realized,prepend=0)
    assert abs(outcomes.sum()-account['pnl'])<.02 and len(outcomes)==account['completed_trades']
    # Matches the replay convention of charging at the opening of the next
    # held bar. Also provide the alternative that books a fee on the fill tick.
    opening_eq=1e6+np.r_[0,cash.cumsum()[:-1]]+prior*close*25
    opening_eq[-1]=eq[-1]
    res=dict(equity=account['equity'],pnl=account['pnl'],net_pct=account['pnl']/1e4,
             completed=len(outcomes),fills=len(fill),won=int(sum(outcomes>0)),
             final_position=account['position'],active_hours=int(sum(prior!=0)),
             max_lots=int(abs(position).max()),off_close=int(sum((fill.bar%12)!=11)))
    for label,curve in [('fill_tick',eq),('next_open',opening_eq)]:
        before=np.r_[1e6,curve[:-1]]
        r=curve/before-1
        res[label+'_hourly_sr']=float(r.mean()/r.std())
        a=np.r_[1e6,curve]
        res[label+'_max_dd_pct']=float(100*np.max(1-a/np.maximum.accumulate(a)))
    print(json.dumps(res,indent=2))
    (OUT/'result.json').write_text(json.dumps(res,indent=2)+'\n')
    pd.DataFrame(dict(step=ticks.step,mid=close,position_after_fill=position,equity=eq,
                      replay_equity=opening_eq)).to_csv(OUT/'realized_path.csv',index=False)
    fill.to_csv(OUT/'realized_fills.csv',index=False)
    return res

if __name__=='__main__':
    reconcile(json.loads((OUT/'session13.json').read_text()),'--final' in sys.argv)
