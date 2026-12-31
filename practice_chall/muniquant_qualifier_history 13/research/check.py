"""Leakage and accounting invariants for the offline studies."""
from data13 import *
import sys
sys.path.insert(0,str(BASE))
from backtest import history,replay
from overlay import base_positions
from features import features

def check():
    f=features()
    assert f.shape==(1566,489)
    # Change the prediction day's outcomes and everything later. The opening
    # feature vector may use its released news, never its close, path or volume.
    i=1396
    saved=R[i:].copy(),Y[i:].copy(),V[i:].copy(),D.loc[i:,['close','volume_lots']].copy()
    try:
        R[i:]*=-2
        Y[i:]*=-2
        V[i:]*=2
        D.loc[i:,['close','volume_lots']]=1
        f2=features()
        pd.testing.assert_frame_equal(f.iloc[:i+1],f2.iloc[:i+1])
        assert not f.iloc[i+1:].equals(f2.iloc[i+1:])
    finally:
        R[i:],Y[i:],V[i:],D.loc[i:,['close','volume_lots']]=saved
    data=history()
    for offset in FOLDS:
        base,_=base_positions(offset)
        for lag in [0,1,2]:
            r=metrics(base,offset,delay=lag)
            b=replay(data,offset,delay=lag)
            for a,key in [('net_pct','return_pct'),('trades','trades'),('hourly_sr','hourly_sharpe'),
                          ('dd_pct','max_dd_pct'),('cost_usd','fees'),('win_pct','hit_pct')]:
                assert np.isclose(r[a],b[key]),(offset,lag,a,r[a],b[key])
    # Check raw cash and fee convention against a simple always-long example.
    z=metrics(np.ones(170),1396)
    x=H.iloc[-2040:].close
    assert np.isclose(z['net_pct'],25*(x.iloc[-1]*(1-.00025)-x.iloc[0]*(1+.00025))/1e4)
    assert z['trades']==1
    print('489 opening features, 27 accounting paths and first-tradable-close test passed.')
if __name__=='__main__':check()
