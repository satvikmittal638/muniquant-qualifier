"""Whole-lot execution over every possible 170-day start, plus ablations and robustness checks."""
from research import (np,pd,days,N,n,ix,cl,op,price,D,R,r,T,past,before,OUT,SESSION,CAPITAL,LOT,FEE,LATE,
                      history,Strategy,replay,sharpe,hac_t)
from my_bot import TRADE_BAND
from numpy.lib.stride_tricks import sliding_window_view

STARTS = np.arange(N-169)
def hourly(daily):
    return daily.repeat(12)


def running(mask,weights=1):
    a = np.bincount(ix[ix>=0],weights=(np.asarray(mask*weights,dtype=float))[ix>=0],minlength=len(T))
    return a.reshape(-1,12).cumsum(axis=1).ravel()


def current_scores():
    # Extract continuous lot scores before the execution band and verify against the live code.
    rows,news=history()
    bot=Strategy(op[0])
    scores=[]
    for j,row in enumerate(rows):
        when=row['timestamp']
        for item in news.get(when,()):
            bot.on_headline(item)
        bot.prepare(when)
        daily = -np.tanh(bot.daily[0]/70) if len(bot.daily)==3 else 0
        intra = -np.tanh(before24[j]/120)
        ene = 0.65*bot.energy+np.sign(bot.energy)*0.85*(abs(bot.energy)>=2)
        demand = 0.5*(bot.demand+1)
        supply = 0.60*bot.supply
        rev = -1 if daily<0 else (2 if daily>0 and not bot.negative_after_close else 0)
        pulse=46/bot.hours**.72 if bot.event_price is not None else 0
        old=(pulse-4*(bot.pressure>=.90)+1.6*daily)/5
        recent=.9*(.5*(daily+intra)+ene-.2+demand+supply)
        scores.append([bot.alpha,old,rev,recent,daily,intra,ene-.2,demand,supply])
        bot.close(when,cl[j])
    return np.array(scores).T


def path(scores,band=.8,cap=2):
    u=np.clip(scores,-cap,cap)
    p=np.zeros(len(u),dtype=np.int8)
    for t in range(1,len(u)):
        p[t]=round(u[t]) if abs(u[t]-p[t-1])>=band else p[t-1]
    return p


def pnl(positions,px=price,fee=FEE):
    p=positions.astype(float)
    costs=abs(np.diff(p,prepend=0))*px[:-1]*LOT*fee
    costs[-1]+=abs(p[-1])*px[-1]*LOT*fee
    dp=p*np.diff(px)*LOT-costs
    equity=CAPITAL+dp.cumsum()
    return dp/np.r_[CAPITAL,equity[:-1]],dp


def rolling(score,band=.8,fee=FEE,delay=0,cap=2):
    # Exact flat restart. Every column is a fresh $1m account. Holdings from the
    # first close onwards, with lagged fills optionally queued for one tick.
    want = np.clip(score,-cap,cap)
    at = STARTS*12
    pos = np.zeros(len(at))
    pending = pos.copy()
    eq = pos+CAPITAL
    peak = eq.copy()
    dd = pos.copy()
    entries = pos.copy()
    sum1,sum2 = pos.copy(),pos.copy()
    for j in range(SESSION):
        idx=at+j
        nxt=np.where(abs(want[idx]-pos)>=band,np.rint(want[idx]),pos) if j else pos
        if delay:
            nxt,pending = pending,nxt
        entries+=(nxt!=0)&(nxt*pos<=0)
        costs=abs(nxt-pos)*op[idx]*LOT*fee
        pos=nxt
        if j==SESSION-1:
            costs+=abs(pos)*cl[idx]*LOT*fee
        change=pos*(cl[idx]-op[idx])*LOT-costs
        ret=change/eq
        sum1+=ret
        sum2+=ret*ret
        eq+=change
        peak=np.maximum(peak,eq)
        dd=np.maximum(dd,1-eq/peak)
    sd=np.sqrt(np.maximum((sum2-sum1**2/SESSION)/(SESSION-1),0))
    sh=np.divide(sum1/SESSION,sd,out=np.zeros_like(sum1),where=sd>0)
    assert (1-dd.max())*CAPITAL>cap*LOT*max(price)*(1+fee)
    return pd.DataFrame(dict(start=days.iloc[STARTS].to_numpy(),end=days.iloc[STARTS+169].to_numpy(),
                             net=eq/CAPITAL-1,sharpe=sh,S2040=sh*np.sqrt(SESSION),trades=entries.astype(int),drawdown=dd))


def tests(scores):
    summary=[]
    for name,score in scores.items():
        p=path(score)
        rr,profit=pnl(p)
        post=profit[LATE*12:]
        years=[profit[hourly((days.dt.year==j).to_numpy())] for j in range(2020,2027)]
        def scale(x):
            return np.sqrt(SESSION)*x.mean()/x.std(ddof=1) if x.std()>0 else 0
        a=post.reshape(-1,12).sum(1)
        summary.append([name,scale(profit),scale(post),scale(profit[600*12:1200*12]),
                        scale(profit[1200*12:1657*12]),scale(profit[1657*12:]),hac_t(a,np.arange(len(a)),10),
                        np.mean(p[LATE*12:]!=0),*[scale(x) for x in years]])
    table=pd.DataFrame(summary,columns=['strategy','all','post','middle','development','final','post_t','exposure',*range(2020,2027)])
    table.to_csv(OUT/'ablations.csv',index=False)
    print(table.iloc[:,:8].round(2).to_string(index=False))


def report_windows(results):
    out=[]
    for label,start in [('all',0),('since_Jul24',LATE),('since_2025',int((days.dt.year<2025).sum()))]:
        for name,df in results.items():
            sub=df.iloc[start:]
            out.append([label,name,len(sub),sub.S2040.min(),sub.S2040.quantile(.10),sub.S2040.median(),
                        sub.S2040.max(),(sub.net>0).mean(),sub.net.min(),sub.net.median(),sub.trades.min(),
                        sub.drawdown.max(),sub.iloc[sub.S2040.argmin()].start.date()])
    res=pd.DataFrame(out,columns=['era','rule','windows','min_S','p10_S','median_S','max_S','positive','min_net',
                                  'median_net','min_trades','max_dd','worst_start'])
    print(res[res.era!='since_Jul24'].round(4).to_string(index=False))
    res.to_csv(OUT/'rolling_summary.csv',index=False)


def generate():
    alpha,old,rev,recent,daily,intra,energy,demand,supply=current_scores()
    def blend(f):
        return alpha*old+(1-alpha)*f
    live=blend(.5*(rev+recent))
    absence=running((n.category=="PHYSICAL_DEMAND")&(n.window=="after_close")&(n.sign<0))==0
    lag=hourly(past(D,3))
    sigma=hourly(pd.Series(D).rolling(30,min_periods=10).std().shift(1).fillna(145).to_numpy())
    z=-lag/np.maximum(sigma,50)
    sign=np.sign(z)
    e=running((n.category=="ENERGY_COSTS")&(n.window=="intraday")&(n.sign<0))
    p=running(n.category=="PHYSICAL_DEMAND",n.sign*n.strength)
    s=running(n.category=="PHYSICAL_DEMAND",n.sign)
    ec=running((n.category=="ENERGY_COSTS")&(n.window!="after_close"),-n.sign)
    sr=running(n.category=="SUPPLY_DISRUPTION",-n.sign)
    alt=-np.sign(lag)+.5*np.sign(hourly(past(D,8)))-.5*np.sign(hourly(past(D,12)))
    weighted=running(n.category=="PHYSICAL_DEMAND",n.sign*(n.strength+.5))
    direction=np.where(lag>0,.5*weighted.clip(-3,1),np.where((lag<0)&absence,1.6,0))
    conditional=blend(direction+.45*intra+.85*np.sign(ec)*(abs(ec)>=2)+.35*sr)
    scores={"conditional":conditional,"incumbent":live,"initial":blend(recent),"recent_alone":recent,"early_alone":old,"energy_intraday":e,
            "lag3_sign":sign,"lag3_linear":z,"lag3_half_sd":sign*(abs(z)>=.5),
            "lag3_one_sd":sign*(abs(z)>=1),"lag3_1.5_sd":sign*(abs(z)>=1.5),
            "lag8_sign":np.sign(hourly(past(D,8))),"lag12_sign":-np.sign(hourly(past(D,12))),
            "cycle_3_8_12":alt,"mom48_fade":-before(48)/240,"lag36_48_fade":-before(12,36)/120,
            "lag30_54_fade":-before24/120,"absence":absence*1.,"reversal_filter":rev,
            "energy_net":ec,"energy_cluster":ec*(abs(ec)>=2),"demand_net":s+1,"demand_strength":2*p+1,
            "supply_net":sr,"no_supply":blend(.5*(rev+recent-.9*supply)),
            "no_energy":blend(.5*(rev+recent-.9*energy)),"no_demand_count":blend(.5*(rev+recent-.9*demand)),
            "no_hourly":blend(.5*(rev+recent-.45*intra)),
            "price_and_absence":blend(.5*(rev+daily+intra)),
            "stable_only":blend(rev),"stable_75":blend(.75*rev+.25*recent),"stable_25":blend(.25*rev+.75*recent)}
    return scores,alpha


before24=before(24,30)
if __name__ == '__main__':
    scores,alpha=generate()
    tests(scores)
    runs={name:rolling(scores[name]) for name in ['conditional','incumbent','initial','energy_intraday','lag3_sign','lag3_one_sd',
                          'lag3_linear','lag8_sign','cycle_3_8_12','mom48_fade','reversal_filter','stable_only',
                          'stable_75','stable_25','price_and_absence']}
    runs['cost_x2']=rolling(scores["conditional"],fee=FEE*2)
    runs['delay_1']=rolling(scores["conditional"],delay=1)
    for band in [.65,.95,1.1]:
        runs['band_'+str(band)]=rolling(scores["conditional"],band=band)
    rows,news=history()
    for i in range(127,N-169,170):
        s=replay(rows,news,i*12,mode="conditional")
        observed=runs['conditional'].iloc[i]
        assert abs(observed.net-s.growth)<1e-9 and abs(observed.sharpe-sharpe(s.returns))<1e-9
        assert observed.trades==len(s.trades)
    report_windows(runs)
    for key,val in runs.items():
        if key=='conditional':
            val.to_csv(OUT/'conditional_rolling.csv',index=False)
    pd.DataFrame({k:v.S2040 for k,v in runs.items()},index=STARTS).assign(end=runs['conditional'].end,early_weight=alpha[::12][STARTS+169]).to_csv(OUT/'windows.csv',index=False)
