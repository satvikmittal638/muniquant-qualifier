"""Counterfactual sizing tests for the review. Does not connect or trade."""
import numpy as np
from robustness import (N, op, cl, factor, risk, analyst, hour, tu, we, supply,
                        coefficient, lot_path, recent, resample, sharpe, year)


def targets(cap, rule):
    scale=cap/5
    base=lot_path(coefficient())
    if rule=='fixed':
        return (scale*base).astype(int)
    daily=coefficient()*factor
    mult=np.clip(.35+.65*risk,.65,1.50)[:,None]
    raw=daily+tu*np.where(supply,30,-120)
    edge=np.sign(raw)*np.maximum(abs(raw)-5,0)
    if rule=='gate15':
        edge[abs(raw)<15]=0
    quiet=.20/(.20+.80*(19-hour)/11)
    waiting=np.where(hour>=9,np.maximum(0,daily[:,None]+np.minimum(60,100*quiet)-10),0)
    after=daily[:,None]-240/np.maximum(1,20-analyst[:,None])-40*(hour==19)
    unit=23*mult/scale
    wed=np.where(analyst[:,None]<=hour,np.rint(after/unit),
                 np.minimum(2*scale,np.rint(waiting/unit)))
    z=np.clip(np.where(we[:,None],wed,np.rint(edge[:,None]/unit)),-cap,cap).astype(int)
    if cap==5 and rule=='fine':
        np.testing.assert_array_equal(z,base)
    return z


def simulate(z,mask,clips):
    p=0
    eq=1_000_000.
    ret=[]
    actions=[]
    cap_hits=0
    for g,o,c in zip(z[mask].ravel().tolist(),op[mask].ravel().tolist(),cl[mask].ravel().tolist()):
        # Conservative allowance for execution cost and interim legs of reversals.
        max_pos=min(20,int((eq-abs(p)*25*o*.00025)/(25*o*1.00050)))
        cap_hits+=abs(g)>max_pos
        goal=max(-max_pos,min(max_pos,g))
        change=max(-5*clips,min(5*clips,goal-p))
        p+=change
        actions.append((abs(change)+4)//5)
        net=25*(p*(c-o)-.00025*o*abs(change))
        ret.append(net/eq)
        eq+=net
    terminal=25*.00025*c*abs(p)
    ret[-1]-=terminal/(eq-net)
    equity=1e6*np.cumprod(1+np.r_[0,ret])
    assert abs(eq-terminal-equity[-1])<1e-4
    a=np.array(actions)
    return (np.array(ret).reshape(-1,12),100*(equity[-1]/1e6-1),
            100*(1-equity/np.maximum.accumulate(equity)).max(),
            (a>2).sum(),(a[1:]+a[:-1]>5).sum(),cap_hits)


if __name__=='__main__':
    full=np.ones(N,bool)
    masks=[full,recent,np.arange(N)>=N-170]
    ref=resample(simulate(targets(5,'fine'),recent,2)[0])
    print('rule cap clips | hourly SR (all 2025-26 last170) | return % (same) | full DD % | full bars >2 clips, consecutive pairs >5, cap binds | 95% paired dSR 2025-26 vs 5-lot/2-clip')
    for cap in (5,10,15,20):
        for rule in (['fine'] if cap==5 else ['fine','gate15','fixed']):
            z=targets(cap,rule)
            for clips in ([1,2] if cap==5 else [8,2,1]):
                results=[simulate(z,m,clips) for m in masks]
                delta=resample(results[1][0])-ref
                print(rule,cap,clips,np.round([sharpe(x[0]) for x in results],5),
                      np.round([x[1] for x in results],2),
                      round(results[0][2],2),*results[0][3:],np.quantile(delta,[.025,.975]).round(5))
