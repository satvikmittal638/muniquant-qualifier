"""Frozen model and same-period comparisons for the last pre-session revision."""
import math
import io
from contextlib import redirect_stdout
from audit import *
from robustness import sh

def final_model():
    with redirect_stdout(io.StringIO()):
        fs=rules()
    return np.where(hourly(fri&absent),4,fs['half']),fs

def check():
    f,fs=final_model()
    table=[]
    for case,fee,lagged in [('normal',FEE,0),('double',2*FEE,0),('delay',FEE,1),('both',2*FEE,1)]:
        df=rolling(f,cap=4,fee=fee,delay=lagged)
        if case=='normal':
            df.to_csv(OUT/'live_rolling.csv',index=False)
        for period,ix in [('all',slice(None)),('pre',slice(0,LATE-169)),('post',slice(LATE,None)),('2025+',slice(sum(years<2025),None))]:
            a=df.iloc[ix]
            table.append([period,case,len(a),a.S2040.median(),a.S2040.min(),a.net.median(),a.net.min(),a.drawdown.max(),a.trades.min(),(a.net>0).mean()])
        if case in ('normal','both'):
            rows,news=history()
            for i in range(127,N-169,170):
                s=replay(rows,news,12*i,delay=lagged,fee=fee)
                assert np.isclose(s.growth,df.net[i],atol=1e-10,rtol=0)
                assert np.isclose(sharpe(s.returns),df.sharpe[i],atol=1e-10,rtol=0)
                assert len(s.trades)==df.trades[i]
            print('10/10 blend replays agree',case)
    df=pd.DataFrame(table,columns=['era','case','n','median','floor','net_med','net_min','max_dd','min_trades','fraction_up'])
    df.to_csv(OUT/'final_stress.csv',index=False)
    print(df.round(4).to_string(index=False))
    rng=np.random.default_rng(9200)
    paired=[]
    for era,sl in [('pre',slice(0,LATE)),('post',slice(LATE,None)),('2025+',slice(sum(years<2025),None))]:
        scores={'blend':f,'adaptive':fs['deployed'],'recent':fs['recent'],'simple':fs['clean'],'friday':fs['fri']}
        data=np.stack([pnl(path(v,cap=4))[1].reshape(-1,12)[sl] for v in scores.values()])
        nday=data.shape[1]
        for span in [5,15,30]:
            idx=rng.integers(nday,size=(5000,math.ceil(nday/span)))
            seq=((idx[:,:,None]+np.arange(span))%nday).reshape(len(idx),-1)[:,:nday]
            w=np.zeros((len(seq),nday))
            np.add.at(w,(np.arange(len(seq))[:,None],seq),1)
            a=w@data.sum(2).T/(12*nday)
            b=w@(data**2).sum(2).T/(12*nday)
            sharps=a/np.sqrt(b-a*a)*np.sqrt(SESSION)
            actual=sh(data.reshape(len(scores),-1))
            for j,name in enumerate(scores):
                diff=sharps[:,0]-sharps[:,j]
                paired.append([era,span,name,actual[0]-actual[j],*np.quantile(diff,[.025,.975])])
    comp=pd.DataFrame(paired,columns=['era','block','comparison','delta','lo','hi'])
    comp.to_csv(OUT/'final_paired.csv',index=False)
    print(comp.query('block==15').round(3).to_string(index=False))

if __name__=='__main__':
    check()
