"""Causality and execution checks for the supplemental research."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import research15 as research
import robustness15 as robust
from backtest15 import simulate as direct,history

class Checks(unittest.TestCase):
    def test_prefix_invariance(self):
        # Remove all later headlines and freeze all still-unknown prices.
        # Include the open at the cutoff and exclude that bar's close.
        ref={key:v for _,key,v in research.features()}
        for start in ['2022-08-11 08:00','2024-02-06 12:00','2025-11-03 19:00','2026-09-30 14:00']:
            k=research.h.timestamp.searchsorted(pd.Timestamp(start))
            self.assertEqual(research.h.timestamp.iloc[k],pd.Timestamp(start))
            p=research.o.copy()
            p[k:]=p[k]
            cl=np.r_[p[1:],p[-1]]
            ret=cl/p-1
            lr=np.log1p(ret)
            op=p[::12]
            daily=cl[11::12]/op-1
            def past(length):
                return np.r_[np.full(length,np.nan),p[length:]/p[:-length]-1]
            rms=np.sqrt(pd.Series(lr**2).rolling(60).mean().shift().to_numpy()[::12])
            with patch.multiple(research,o=p,c=cl,r=ret,logr=lr,oo=op,mid=p.reshape(-1,12),
                  rd=daily,prev=research.shift(daily,1,np.nan),move=past,pre=past(60),
                  intraday=p/op.repeat(12)-1,rms=rms,eod=np.where(research.ix<=k,research.eod,0),
                  n=research.n[research.n.bar<=k]):
                for _,key,v in research.features():
                    self.assertTrue(np.array_equal(v[:k+1],ref[key][:k+1]),(start,key))

    def test_forecast_readiness(self):
        pred=robust.forecasts()[2]
        self.assertTrue(np.all(pred[robust.year>=2022]>0))
        for y in (2023,2025,2026):
            k=robust.days[robust.year==y][55]
            with patch.object(robust,'logr',np.where(robust.ix>=12*k,0.001,robust.logr)):
                shadow=robust.forecasts()[2]
            np.testing.assert_array_equal(pred[:k+1],shadow[:k+1])

    def test_dollar_execution(self):
        bars,news=history()
        for mask in (research.train,research.valid,research.later,research.ix>=research.N-research.H):
            i,j=np.flatnonzero(mask)[[0,-1]]
            v=direct(bars,news,int(i),int(j)+1)
            u=research.simulate(research.base,mask)
            self.assertAlmostEqual(u['net'],v['net_pct'],8)
            self.assertAlmostEqual(u['sr'],v['hourly_sharpe']*research.H**.5,9)
            self.assertEqual(u['trades'],v['trades'])

    def test_production_source(self):
        root=research.ROOT
        embedded=(root/'SOLUTION.md').read_bytes().split(b'```python\n')[1].split(b'```\n')[0]
        self.assertEqual(embedded,(root/'my_bot.py').read_bytes())

if __name__=='__main__':
    unittest.main()
