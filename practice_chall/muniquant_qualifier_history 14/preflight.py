"""Offline end-to-end comparison, all ten sessions including execution faults."""
import time
import logging
from unittest.mock import patch
import numpy as np
import my_bot as bot
from test_bot import Replay
from backtest import dataset,simulate
from strategy import Strategy
from muniquant_client import ServerUnavailable


class SimulatedClient(Replay):
    def __init__(self,rows,fault=False):
        super().__init__(rows)
        self.fault=fault
        self.attempts=0
        self.timing=[]
        self.faults=0
        self.steps=[]
        self.step=-1
        self.order_steps=set()

    def stream(self,**kwargs):
        for msg in super().stream(**kwargs):
            if msg.get('type')=='tick':
                self.step=msg['step']
                if self.fault and self.step%89==30:
                    msg['recovered']=True
                if self.fault and self.step%131==40:
                    msg['ts']=1.
            start=time.perf_counter()
            yield msg
            self.timing.append(1.e3*(time.perf_counter()-start))

    def order(self,side,qty):
        self.attempts+=1
        assert self.step not in self.order_steps
        self.order_steps.add(self.step)
        if self.fault:
            assert self.step%89!=30 and self.step%131!=40
            if self.attempts%23==0:
                self.faults+=1
                if self.attempts%46==0:
                    super().order(side,qty)
                raise ServerUnavailable(503,'simulated interrupted confirmation')
        return super().order(side,qty)


def main():
    logging.getLogger('qualifier').setLevel(logging.ERROR)
    data=dataset()
    for fault in [False,True]:
        tested=attempts=failures=0
        times=[]
        for offset in range(127*12,len(data),2040):
            rows=data[offset:offset+2040]
            c=SimulatedClient(rows,fault)
            info=bot.Signals()
            info.var,info.close,info.pending=rows[0][5],rows[0][2],[]
            with patch.object(bot,'CLOCK',[row[:2] for row in rows]):
                bot.trade(c,info)
            if not fault:
                strategy=Strategy()
                held=0
                for i,(bar,weekday,price,_,news,var) in enumerate(rows):
                    want=strategy.target(bar,weekday,news,var,price,held)
                    held=want if i else 0
                    assert c.positions[i]==held
                assert c.orders==simulate(rows,Strategy())[-1]
            assert max(map(abs,c.positions))<=5
            tested+=len(rows)
            times.extend(c.timing)
            attempts+=c.attempts
            failures+=c.faults
        print('fault mode, bars, attempts, simulated confirmation errors, p99/max local ms',
              fault,tested,attempts,failures,np.round(np.quantile(times,[.99,1.]),3))

if __name__=='__main__':
    main()
