"""Paired comparison of sizing, latency sensitivity and post-hoc analyst timing changes."""
from critique import *
from robustness import bootstrap

def proposed(earliest=1,move=0):
    # Reduce 10:xx size by a factor. Shift a fraction of 12:xx positions by one hour.
    v=current.copy()
    weak=slot(pub==10).astype(bool)
    v[weak]=np.rint(earliest*v[weak])
    change=np.rint(move*v)*slot(pub==12)
    return v-change+np.roll(change,-1)

def throttle(pos,period=60):
    pnl=account(pos).reshape(N,12).sum(1)
    total=pd.Series(pnl).rolling(period).sum().shift().fillna(0).to_numpy()
    return np.round(pos*np.repeat(np.where(total<0,.5,1.),12))

def clip_fill(v,capacity):
    a=np.zeros_like(v)
    prev=0
    for j in range(len(v)):
        prev+=max(-capacity,min(capacity,v[j]-prev))
        a[j]=prev
    return a

def run():
    grid={'current':current,'half10':proposed(.5),'drop10':proposed(0),'half12':proposed(1,.5),
          'move12':proposed(1,1),'both':proposed(0,1),'bothHalf':proposed(.5,.5),
          'lightEMA':2*current+e,'fullPlus':2*proposed(0,1)+e,'halfPlus':2*proposed(.5,.5)+e,
          'throttle60':throttle(current)}
    print(test(grid).round(2).to_string())
    for mask in [alltime,post]:
        print(bootstrap(grid,mask,B=5000).round(2).to_string())
    for k in ['lightEMA','fullPlus','halfPlus']:
        for capacity in [5,10,15]:
            v=clip_fill(grid[k],capacity)
            print('clip',k,capacity,'all post last',sharpes(v)[[0,3,4]].round(2))
    print('Extra timing PnL by year and after removing top 3 and 5 incremental trades')
    for name,v in grid.items():
        if name=='current' or 'Plus' in name or 'EMA' in name:continue
        diff=(account(v)-account(current)).reshape(N,12).sum(1)
        print(name,[round(diff[y==yr].sum()) for yr in range(2022,2027)],np.round([np.sort(diff)[:-k].sum() for k in (3,5)]))
    print('Causal adaptive sizing on rolling intervals. Minimum annualized SR and median')
    for period in [30,60,90,120]:
        path=rolling(throttle(current,period))
        print(period,np.nanmin(path),np.nanmedian(path),sharpes(throttle(current,period))[:5].round(2))
    print('original',np.nanmin(rolling(current)),np.nanmedian(rolling(current)))

if __name__=="__main__":run()
