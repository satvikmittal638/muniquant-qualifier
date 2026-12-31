"""Separate occurrence from strength by changing only observed headline magnitudes."""
import numpy as np
from scipy.stats import ks_2samp, kstest, beta, pearsonr, linregress, spearmanr, ttest_1samp
from scipy.signal import lfilter
from search import N, n, tags, idx, op, cl, production, supply, analyst, strength, tu, we, lr, prod, year, recent, hour, h
from robustness import risk, y, resample, sharpe
from critique import exact_pnl
from shadow import alternatives, replay
from my_bot import history

ordinary=~we
early=(year>=2020)&(year<=2024)
masks=[year>0,early,year==2025,year==2026,recent,np.arange(N)>=N-170]
supply_s=strength.SUP_pre_p.values.reshape(N,12)[:,0]
ar_s=strength.ANA_int_n.values.reshape(N,12).sum(axis=1)

def audit():
    aligned=n.tradable_from_bar.isin(idx)
    t=n.loc[aligned].copy()
    tag=tags[aligned]
    w=t.tradable_from_bar.dt.weekday
    groups=[(tag=='PRO_pre_n'),(tag=='SUP_pre_p')&(w==1),(tag=='ANA_int_n')&(w==2)]
    groups+=[~(groups[0]|groups[1]|groups[2])]
    s=t.strength
    fit=beta.fit(s,floc=0,fscale=1)
    print('Headlines, matched, mean, std, range',len(n),len(s),s.mean(),s.std(),s.min(),s.max())
    for args in [(2.2,2.2),fit]:
        print(args,kstest(s,'beta',args=args))
    for g in groups:
        i=idx.get_indexer(t.tradable_from_bar[g])
        print('group',g.sum(),'KS vs other',ks_2samp(s[g],s[groups[-1]]).pvalue,'abs return, volume, spread t')
        for z in [abs(lr.ravel()[i]),h.volume_lots.values[i],h.avg_spread_usd.values[i]]:
            c=pearsonr(s[g],z).statistic
            print(round(c*np.sqrt((g.sum()-2)/(1-c*c)),3),end=' ')
        print()
    for dates in [early,year==2025,year==2026]:
        g=production&dates
        reg=linregress(prod[g],y[g])
        print('prod year',year[g][0],g.sum(),'intercept,slope,se,t,p,95% approximate',
              np.round([reg.intercept,reg.slope,reg.stderr,reg.slope/reg.stderr,reg.pvalue,
                        reg.slope-1.96*reg.stderr,reg.slope+1.96*reg.stderr],5))
        for a in [~production]+[production&(prod>=u)&(prod<v) for u,v in zip([0,.25,.4,.55,.7],[.25,.4,.55,.7,1])]:
            print((a&dates).sum(),round(y[a&dates].mean(),2),end=' | ')
        print()
        for x in [production,production*(.5+prod)]:
            X=np.column_stack([np.ones(dates.sum()),x[dates]])
            residual=y[dates]-X@np.linalg.lstsq(X,y[dates],rcond=None)[0]
            print('BIC',len(residual)*np.log(np.mean(residual**2))+2*np.log(len(residual)))
    z=lr.sum(axis=1)
    for name,g,x,v in [('Tue',tu&supply,supply_s,z),
                       ('Wed',we&(analyst<20),ar_s,(lr*(hour>=analyst[:,None])).sum(axis=1))]:
        print(name,g.sum(),'r, p, Spearman',pearsonr(x[g],v[g]),spearmanr(x[g],v[g]))
        for yr in range(2020,2027):
            a=g&(year==yr)
            print(yr,round(pearsonr(x[a],v[a]).statistic,3),end=' ')
        print()
    assert (ar_s[we]<=1).all()
    g=tu&supply&(year==2026)&(supply_s<.35)
    print('Tue <.35',g.sum(),z[g].mean(),'30*(.5+s) range',np.min(30*(.5+supply_s[g])),np.max(30*(.5+supply_s[g])))

def forecast(x,hmm):
    if hmm:
        grid=np.arange(-60.,91.,15.)
        w=np.full((len(x),len(grid)),1/len(grid))
        b=np.zeros_like(x)
        for j in range(N):
            if j:
                b[:,j]=(w*grid).sum(axis=1)
            w=(.995*w+.005/len(grid))*np.exp(-.5*((y[j]-x[:,j,None]*grid)/108.)**2)
            w/=w.sum(axis=1,keepdims=True)
        return b
    decay=.5**(1/60)
    def past(a):
        z=lfilter([1],[1,-decay],a,axis=1)
        z[:,250:]-=decay**250*z[:,:-250]
        return np.column_stack([np.zeros(len(a)),z[:,:-1]])
    b=np.clip(past(x*y)/(past(x*x)+3),-90,90)
    b[:,:60]=0
    return b


def paths(x,hmm=True,tue_scale=1,wed_scale=1):
    b=forecast(x,hmm)
    daily=b*x
    unit=23*(np.ones(N) if hmm else np.clip(.35+.65*risk,.65,1.5))
    edge=daily+tu*np.where(supply,30*tue_scale,-120)
    pos=np.repeat(np.rint(np.sign(edge)*np.maximum(abs(edge)-5,0)/unit)[:,:,None],12,axis=2)
    ss=np.broadcast_to(wed_scale,(len(x),N))
    for k in hour[1:]:
        post=daily[:,we]-240*ss[:,we]/np.maximum(1,20-analyst[we])-40*(k==19)
        before=np.maximum(daily[:,we]+min(60,20/(.2+.8*(19-k)/11))-10,0)
        pos[:,we,k-8]=np.where(analyst[we]<=k,np.rint(post/unit[we]),np.minimum(2,np.rint(before/unit[we])))
    return np.clip(pos,-5,5).astype(np.int8)


def scores(z):
    out=[]
    for m in masks:
        a=z[:,m].reshape(len(z),-1)
        o=op[m].ravel()
        c=cl[m].ravel()
        cash=25*(a*(c-o)-.00025*o*abs(np.diff(a,axis=1,prepend=0)))
        cash[:,-1]-=.00025*25*c[-1]*abs(a[:,-1])
        eq=1e6+cash.cumsum(axis=1)-cash
        r=cash/eq
        out.append(r.mean(axis=1)/r.std(axis=1,ddof=1))
    return np.array(out).T


def test(hmm=True,reps=1999):
    print('Bayesian' if hmm else 'Deployed','full 2020-24 2025 2026 2025-26 last170')
    baseline=np.where(production,.2+prod,-.3)[None,:]
    z=paths(baseline,hmm)
    model=alternatives()['HMM two orders' if hmm else 'Deployed two orders'][0]
    assert np.array_equal(z.ravel(),replay(model,list(history()),clips=2))
    binary=paths((production.astype(float)-.3)[None,:],hmm)
    variants={'binary':binary,'pure':paths((2*prod-.3)[None,:],hmm),
              'blend .2':paths((production*(.2+prod)/.7-.3)[None,:],hmm),'base':z,
              'blend .8':paths((production*(.8+prod)/1.3-.3)[None,:],hmm),
              'threshold':paths(((prod>=.5)-.15)[None,:],hmm),
              'Tue':paths(baseline,hmm,tue_scale=.5+supply_s),
              'Wed':paths(baseline,hmm,wed_scale=.5+ar_s)}
    g=tu&supply&(year==2026)&(supply_s<.35)
    a,b=z[0,g,0],variants['Tue'][0,g,0]
    print('12 weak Tues, original and with scaling',a,b,'newly flat',np.sum((a!=0)&(b==0)))
    for name,a in variants.items():
        print(name,scores(a)[0].round(5),'net %',round(100*(np.prod(1+exact_pnl(a[0],masks[0]))-1),3))
    for m in [masks[0],recent]:
        diff=resample(exact_pnl(z[0],m))-resample(exact_pnl(binary[0],m))
        print('Strength - binary',m.sum(),'CI',np.quantile(diff,[.025,.975]).round(5))
    # Permute magnitudes only among actual production days within year and weekday.
    rng=np.random.default_rng(130)
    ids=[np.where(production&(year==yr)&(np.arange(N)%5==k))[0] for yr in np.unique(year) for k in range(5)]
    null=[]
    for j in range(0,reps,100):
        x=np.tile(baseline,(min(100,reps-j),1))
        for ii in ids:
            x[:,ii]=rng.permuted(x[:,ii],axis=1)
        null.append(scores(paths(x,hmm)))
    null=np.vstack(null)
    print('Conditional null SR quantiles',np.quantile(null,[.025,.5,.975],axis=0).round(5))
    print('One-sided p',((1+(null>=scores(z)).sum(axis=0))/(1+reps)).round(5),flush=True)

    for name,events,values in [('Tue',tu&supply,supply_s),('Wed',we&(analyst<20),ar_s)]:
        null=[]
        for j in range(0,reps,100):
            q=np.tile(values,(min(100,reps-j),1))
            for yr in np.unique(year):
                g=events&(year==yr)
                q[:,g]=rng.permuted(q[:,g],axis=1)
            # Only perturb the trades of interest. All prices and fitted production coefficients remain fixed.
            block=np.repeat(z,len(q),axis=0)
            unit=23*(np.ones(N) if hmm else np.clip(.35+.65*risk,.65,1.5))
            pred=(forecast(baseline,hmm)*baseline)[0]
            if name=='Tue':
                edge=pred+30*(.5+q)
                value=np.rint(np.sign(edge)*np.maximum(abs(edge)-5,0)/unit)
                block[:,events,:]=np.clip(value[:,events,None],-5,5)
            else:
                for k in hour[1:]:
                    ix=events&(analyst<=k)
                    edge=pred[ix]-240*(.5+q[:,ix])/(20-analyst[ix])-40*(k==19)
                    block[:,ix,k-8]=np.clip(np.rint(edge/unit[ix]),-5,5)
            null.append(scores(block))
        null=np.vstack(null)
        print(name,'Conditional one-sided p',((1+(null>=scores(variants[name])).sum(axis=0))/(1+reps)).round(5))

if __name__=='__main__':
    audit()
    test(True)
    test(False)
