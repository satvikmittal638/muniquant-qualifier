"""True cold-start replays and integer fractional-exposure benchmark."""
from verify_v2 import *
from my_bot import Strategy as Daily

def cold():
    _,bars,news=history()
    ref=tilt(mtrade(same_day=True))
    frames=[]
    for name,cls,q in [('Live',Daily,core),('V2',v2.Strategy,ref)]:
        rows=[]
        for l in range(N-169):
            # After five complete days all calendar inputs are in-sample. Prices
            # are always public. Use the actual class during the first week.
            a=12*l
            obj=cls() if cls==Daily else cls(prices[max(0,a-60):a+1])
            p=q.copy()
            p[a]=0
            for msg in Replay(bars[a:a+73],news).stream():
                want=obj.update(msg)
                if want is not None:
                    p[a+msg['step']+1]=want
            np.testing.assert_array_equal(p[a+60:a+73],q[a+60:a+73])
            if l%5==0: np.testing.assert_array_equal(p[a:a+73],q[a:a+73])
            row=dict(name=name,day=l,date=d.date[l],end=d.date[l+169],**analyse(p,l,l+170))
            rows.append(row)
            if l%51==0 or l in (split,N-170):
                sim=simulate(bars,news,l,l+170) if cls!=Daily else Replay(bars[a:a+2040],news).run()
                np.testing.assert_array_equal(sim.held,p[a:a+2040])
                np.testing.assert_allclose(sim.returns,paths(p,l,l+170)[0],atol=1e-12)
        frames+=rows
    df=pd.DataFrame(frames)
    df.to_csv(OUT/'cold.csv',index=False)
    for label,sub in [('all',df),('post',df[df.day>=split]),('Monday',df[df.day%5==0])]:
        print(label,sub.groupby('name')[['sr','net','trades','dd']].agg(['min','median','max']).round(3).to_string())
        v=sub.pivot(index='day',columns='name',values='sr')
        diff=v.V2-v.Live
        print('V2 ahead',sum(diff>0),len(diff),'min/median/max delta',diff.min(),diff.median(),diff.max())
        print(sub[sub.name=='V2'].nsmallest(1,'sr').round(3).to_string(index=False))

def fraction(q,frac,starts,limit=2040):
    # Only change target when intended fraction changes. Mark existing lots
    # before order, buy on ask and sell on bid, costs on both sides of flips.
    ix=starts*12
    eq=np.full(len(ix),1e6)
    lots=np.zeros(len(ix),int)
    pnl=np.zeros((len(ix),limit))
    count=lots.copy()
    clips=lots.copy()
    maxclip=lots.copy()
    old=lots.copy()
    for t in range(limit):
        z=ix+t
        f=q[z+1] if t+1<limit else np.zeros(len(z))
        before=eq.copy()
        eq+=lots*(cp[z]-ap[z])*25
        fill=cp[z]*(1+np.sign(f)*.00025)
        goal=np.sign(f)*np.minimum(20,np.floor(frac*abs(f)*eq/(25*fill))).astype(int)
        new=np.where(f!=old,goal,lots).astype(int)
        count+=(new!=0)&(new*lots<=0)
        change=abs(new-lots)
        eq-=change*cp[z]*25*.00025
        nclip=(change+4)//5
        clips+=nclip
        maxclip=np.maximum(maxclip,nclip)
        assert np.all(abs(new)*cp[z]*25<=eq) and np.all(abs(new)<=20)
        lots=new
        old=f
        pnl[:,t]=eq/before-1
    assert np.all(lots==0)
    return pd.DataFrame(dict(day=starts,net=(eq-1e6)/1e4,sr=np.sqrt(2040)*pnl.mean(1)/np.maximum(1e-12,pnl.std(1)),trades=count,orders=clips,maxclips=maxclip))
def sizing():
    q=tilt(mtrade(same_day=True))
    rows=[]
    for name,x in [('Live',core),('V2',q)]:
        for frac in [.06,.08,.10]:
            df=fraction(x,frac,np.arange(N-169))
            df['name']=name
            df['unit']=frac
            rows.append(df)
    frame=pd.concat(rows,ignore_index=True)
    frame.to_csv(OUT/'fraction.csv',index=False)
    print('Fraction per unit, with rounding and 5-lot clips')
    for L in [0,split]:
        print(frame[frame.day>=L].groupby(['name','unit']).agg({'sr':['min','median'],'trades':['min','median'],'net':['min','median'],'maxclips':'max'}).round(3))
if __name__=='__main__':
    cold()
    sizing()
