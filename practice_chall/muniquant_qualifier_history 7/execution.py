"""Whole-lot replay. Target changes use the last bar's close. Marks include idle hours."""
from audit import *

def replay(pos,mask=alltime,cost=2.5,delay=0,fraction=False,clip=True):
    # All masks passed here are contiguous. Reset to cash at the beginning of the period.
    assert np.all(np.diff(np.where(mask)[0])==1)
    idx=np.flatnonzero(np.repeat(mask,12))
    wanted=shift(pos[idx],delay)
    equity=1e6
    peak=equity
    dd=0
    trades=[]
    path=[]
    fees=0
    lots=0
    start=equity
    prior=target=0
    for request,j in zip(wanted,idx):
        price=op[j]
        unit=25*price
        if prior!=request or not fraction:
            maxlots=min(20,int(equity/(unit*(1+np.sign(request)*cost*1e-4))))
            target=int(np.sign(request)*min(maxlots, int(abs(request)*equity/(unit*(1+np.sign(request)*cost*1e-4))) if fraction else abs(request)))
        prior=request
        nextlots=lots+max(-5,min(5,target-lots)) if clip else target
        old=equity
        if lots*nextlots<=0 and lots!=nextlots:
            between=equity-abs(lots)*unit*cost*1e-4
            if lots: trades.append(between-start)
            if nextlots: start=between
        fee=abs(nextlots-lots)*unit*cost*1e-4
        fees+=fee
        lots=nextlots
        equity+=(cl[j]-price)*lots*25-fee
        if j==idx[-1] and lots:
            fee=abs(lots)*cl[j]*25*cost*1e-4
            equity-=fee
            fees+=fee
            trades.append(equity-start)
        path.append(equity/old-1)
        peak=max(peak,equity)
        dd=max(dd,1-equity/peak)
    assert abs(sum(trades)+1e6-equity)<1e-5
    trades=np.asarray(trades)
    return dict(ret=100*(equity/1e6-1),trades=len(trades),hit=100*np.mean(trades>0),
                sharpe=sr(np.array(path)),dd=100*dd,fees=fees,ex3=100*(equity-1e6-sum(sorted(trades)[-3:]))/1e6)

def verify_proposals():
    grid={'AR':slot(ar,14,16),'AR13':slot(late,14,17),'graded':graded/4,
          'ema12':ema(12,26),'ema16':ema(16,48),'rsi14':momentum(),'rsi21':momentum(21),
          'macro':mac,'C1 equal':(slot(ar,14,16)+momentum())/2,
          'C3 equal':(graded/4+momentum()+ema(16,48))/3}
    rows={}
    for name,pos in grid.items():
        p=replay(pos,fraction=True,clip=False)
        p['recent']=replay(pos,rec,fraction=True,clip=False)['sharpe']
        p['post']=replay(pos,post,fraction=True,clip=False)['sharpe']
        p['postClip']=replay(pos,post,fraction=True,clip=True)['sharpe']
        rows[name]=p
    return pd.DataFrame(rows).T

if __name__=='__main__':
    print(verify_proposals().round(2).to_string())
