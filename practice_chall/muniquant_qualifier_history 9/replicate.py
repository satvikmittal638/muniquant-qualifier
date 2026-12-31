"""Replicate supplied exposure-fraction benchmarks with whole lots and flat first bar.
Aims at same-tick fills even for multi-clip orders, then checks one clip per bar.
"""
from friday import *
from research import ROOT

def simulate(weight,starts,duration=170,fee=FEE,shift=0,single=False):
    at=starts*12
    pos=np.zeros(len(at))
    eq=pos+CAPITAL
    peak=eq.copy()
    dd=pos.copy()
    entries=pos.copy()
    s1=pos.copy()
    s2=pos.copy()
    violations=pos.copy()
    series=[]
    for j in range(duration*12):
        idx=at+j
        tick=idx%12
        px=op[idx]
        before=eq.copy()
        if j==0:
            desired=pos
        elif j==1 or (tick==shift).any() or (shift and (tick==0).any()):
            w=weight[idx//12]
            if shift and (tick==0).all():
                w=w*0
            maxlots=np.minimum(20,np.floor(np.abs(w)*eq/(px*(1+fee*np.sign(w))*LOT)))
            desired=np.sign(w)*maxlots
        elif not single:
            desired=pos
        target=desired
        violations+=abs(target-pos)>5
        if single:
            target=pos+np.clip(target-pos,-5,5)
        entries+=(target!=0)&(target*pos<=0)
        eq-=abs(target-pos)*px*LOT*fee
        pos=target
        eq+=pos*(cl[idx]-px)*LOT
        if j==duration*12-1:
            eq-=abs(pos)*cl[idx]*LOT*fee
        rt=eq/before-1
        if duration==N:
            series.append((eq[0],rt[0],entries[0]))
        s1+=rt
        s2+=rt**2
        peak=np.maximum(eq,peak)
        dd=np.maximum(dd,1-eq/peak)
    k=duration*12
    raw=s1/k/np.sqrt((s2-s1**2/k)/(k-1))
    if duration==N:
        level,returns,entry=np.array(series).T
        simulate.tape=pd.DataFrame(dict(net=level[SESSION-1::12]/np.r_[CAPITAL,level[11:-SESSION:12]]-1,
            annual=(pd.Series(returns).rolling(SESSION).mean()/pd.Series(returns).rolling(SESSION).std()).to_numpy()[SESSION-1::12]*np.sqrt(252*12),
            trades=entry[SESSION-1::12]-np.r_[0,entry[11:-SESSION:12]]))
    return pd.DataFrame(dict(annual=raw*np.sqrt(252*12),S2040=raw*np.sqrt(SESSION),net=eq/CAPITAL-1,dd=dd,trades=entries,multiclip=violations))


def run():
    s4=np.where(fri,np.where(absent,1.,-.3),0)
    x=-past(simple,3)+.5*past(simple,8)-.5*past(simple,12)
    threshold=pd.Series(x).expanding(min_periods=60).std().shift(1).to_numpy()
    s8=np.sign(x)*(abs(x)>threshold)
    c1=(s4+.25*s8).clip(-1,1)
    out=[]
    rolling_path=[]
    for label,wt,cost,shift,single in [('S1',fri*absent*1.,FEE,0,False),('S4',s4,FEE,0,False),('S4_09',s4,FEE,1,False),
                                       ('S8',s8,FEE,0,False),('C1',c1,FEE,0,False),('C1_2x',c1,FEE*2,0,False),
                                       ('C1_09',c1,FEE,1,False),('C1_one_clip',c1,FEE,0,True)]:
        a=simulate(wt,STARTS,fee=cost,shift=shift,single=single)
        allrun=simulate(wt,np.array([0]),duration=N,fee=cost,shift=shift,single=single).iloc[0]
        b=simulate.tape
        rolling_path.append([label,b.trades.min(),b.annual.min(),b.annual.median(),*b.annual.iloc[[-341,-171,-1]],*b.net.iloc[[-341,-171,-1]]])
        out.append([label,allrun.annual,allrun.S2040,allrun.net,allrun.dd,a.trades.min(),a.annual.min(),a.annual.median(),(a.net>0).mean(),
                    a.iloc[LATE:].S2040.median(),a.multiclip.median(),*a.annual.iloc[[-341,-171,-1]],*a.net.iloc[[-341,-171,-1]]])
    tbl=pd.DataFrame(out,columns=['model','annual','S2040','net','dd','mintrades','minann','medann','positive','median_post_S','multi','a1','a2','a3','net1','net2','net3'])
    tbl.to_csv(OUT/'replication.csv',index=False)
    print(tbl.round(3).to_string(index=False))
    cont=pd.DataFrame(rolling_path,columns=['rule','min_entries','minann','medann','a1','a2','a3','net1','net2','net3'])
    cont.to_csv(OUT/'continuous_windows.csv',index=False)
    print('Continuous path slices',cont.round(3).to_string(index=False))

if __name__=='__main__':
    run()
