"""Audit of the third note. Recompute prior rules separately from the live implementation."""
from deep_checks15 import np,pd,d,h,wd,ix,years,year,mon,tue,hr,o,r,c,N,D,H,eod,fee,rolling,score,adaptive,old,new
from verify15 import summary,rd,days
from my_bot import BARS
from scipy.stats import ttest_ind
from scipy.stats import t as student

month=d.date.dt.month.to_numpy()
wed=wd==2
fri=wd==4
firsthalf=month<7
prev=pd.Series(rd).shift().to_numpy()
intraday=c[11::12]/o[6::12]-1
tuesday=c[11::12]/o[1::12]-1
rms=np.sqrt(pd.Series(np.log1p(r)**2).rolling(60).mean().shift().to_numpy()[::12])
overlay=adaptive()


def compare():
    print("Live calendar, Mondays total and January-June")
    dates=pd.to_datetime(BARS[::12])
    print(sum(dates.weekday==0),sum((dates.weekday==0)&(dates.month<7)))
    for label,idx,up,move in [
        ("Monday second half",mon,~firsthalf,rd),
        ("First-half Monday after rising Fri",mon&firsthalf,prev>0,rd),
        ("Tue opening after losing Monday",tue&np.isfinite(prev),prev<0,r[::12]),
        ("Wed afternoon after rising morning",wed,o[6::12]>o[::12],intraday)]:
        print(label,summary(move[idx&up]),summary(move[idx&~up]),ttest_ind(move[idx&up],move[idx&~up],equal_var=False))
    print("Tue from 09 after a positive prior move, then nonpositive comparison, Welch test, annual means in bp")
    for j in range(1,11):
        x=d.open.pct_change(j).to_numpy()
        u=tue&(x>0)
        f=tue&(x<=0)
        t,p=ttest_ind(tuesday[u],tuesday[f],equal_var=False)
        print(j,summary(tuesday[u]),round(tuesday[f].mean()*1e4,2),round(t,2),round(p,5),[round(1e4*tuesday[u&(year==y)].mean(),2) for y in range(2021,2027)])
    print("Expanding year selection across 1-10 days. Which lag would prior data have chosen?")
    for y in range(2022,2027):
        stats=[]
        for k in range(1,11):
            x=d.open.pct_change(k).to_numpy()
            u=tue&(x>0)
            stats.append((student_stat(tuesday[u&(year<y)]),k))
        k=min(stats)[1]
        print(y,k,round(1e4*tuesday[tue&(year==y)&(d.open.pct_change(k).to_numpy()>0)].mean(),2))


def student_stat(x):
    return x.mean()/x.std(ddof=1)*len(x)**.5


def weights(keep_mon=False, wed_size=1,lag=5,threshold=.004,adapt=True,scale=1):
    base=2*fri.astype(int)-2*(mon&~firsthalf)-int(keep_mon)*(mon&firsthalf&(prev>0))
    if lag:
        base-=1*(tue&(d.open.pct_change(lag).to_numpy()>0))
    w=base.repeat(12)
    w[(hr==0)&tue.repeat(12)]=np.where(prev[tue]<0,3,0)
    w-=((hr>=6)&wed.repeat(12))*np.where(((o[6::12]>o[::12])&(wed_size==2)).repeat(12),2,int(wed_size>0))
    w=np.where(eod,np.array([3,4,4,4,5])[wd].repeat(12),w)
    w*=scale
    w=np.where((rms>threshold).repeat(12),np.sign(w)*np.ceil(abs(w)/2),w)
    if adapt:
        w=np.clip(w+scale*overlay,-5*scale,5*scale)
    return w


def replay(w,first=0,last=N,cap=5):
    eq=1e6
    pos=0
    ret=[]
    big=0
    for i in range(first,last):
        goal=w[i] if i!=first else 0
        delta=goal-pos
        limit=min(20,int(eq//(25*o[i]*(1+fee))))
        assert abs(goal)<=limit
        big+=abs(delta)>5
        qty=max(-cap,min(cap,delta))
        pos+=qty
        pnl=25*(pos*(c[i]-o[i])-abs(qty)*fee*o[i])
        if i==last-1:
            pnl-=25*abs(pos)*fee*c[i]
        ret.append(pnl/eq)
        eq+=pnl
    return score(ret),big,100*(eq/1e6-1)


def variants():
    print("Variant full, early, late, disjoint minimum, first 170 days of year mean/min, rolling min/p10/median, >5 adjustments")
    for adapt in [False,True]:
        print("Adaptive",adapt)
        for name,params in [("original",(True,2,3)),("fix1",(False,2,3)),("fix2",(False,1,3)),
            ("fix3",(False,0,3)),("fix4",(False,1,5)),("fix5",(False,0,0)),("fix6",(False,0,5)),
            ("only5d",(True,2,5)),("onlyWed",(True,1,3)),("fix4_4d",(False,1,4))]:
            w=weights(*params,adapt=adapt)
            allsr,big,_=replay(w)
            sr,_,_=rolling(w)
            jan=[sr[days[year==y][0]] for y in range(2021,2027)]
            print(name,np.round([allsr,replay(w,36,12*days[new][0])[0],replay(w,12*days[new][0])[0],sr[::-170].min(),
                      np.mean(jan),min(jan),sr.min(),np.percentile(sr,10),np.median(sr),big],3))
            if name in ["original","fix4"]:
                print("Disjoint",np.round(sr[::-170][::-1],3))
                print("January",np.round(jan,3))
    print("Vol sensitivity fix4 and RSI. Full SR, minimum disjoint, rolling min/p10/median")
    for v in [.0035,.004,.0045,.005,1.]:
        w=weights(threshold=v)
        sr,_,_=rolling(w)
        print(v,np.round([replay(w)[0],sr[::-170].min(),sr.min(),np.percentile(sr,10),np.median(sr)],3))
    print("Scale, max executed per bar, full SR, adjustments over five, net %, then latest 170 days")
    for scale in [1,2,3]:
        for cap in [5,10,30]:
            w=weights(scale=scale)
            print(scale,cap,np.round(replay(w,cap=cap)+replay(w,N-H,cap=cap),3))


if __name__=="__main__":
    compare()
    variants()


def final_version():
    w=weights()
    sr,ret,trades=rolling(w,clip=10)
    print("Final bot, two five-lot clips if time permits")
    print("Full, 2021-24, 2025-26, SR170",
          np.round([replay(w,cap=10)[0],replay(w,36,12*days[new][0],10)[0],replay(w,12*days[new][0],cap=10)[0]],3))
    print("Rolling SR170 min, p10, median, max",np.round(np.percentile(sr,[0,10,50,100]),4))
    print("Disjoint SR170",np.round(sr[::-170][::-1],4))
    print("Minimum trades",int(trades.min()))
    print("Required first-bar target from final historical close")
    from my_bot import Strategy,seed
    print(Strategy(seed()).on_bar(BARS[0]))


if __name__=="__main__":
    final_version()
