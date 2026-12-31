"""Trend families. Compare actual returns with a simulated null retaining daily paths."""
from audit import *

def grid():
    strategies={}
    for a,b in [(6,18),(8,24),(12,26),(12,36),(16,48),(18,54),(20,60),(24,96),(32,96)]:
        strategies[f'EMA{a}/{b}']=ema(a,b)
    for k in [8,10,12,14,16,18,21,24,28]:
        for level in [65,70,75]:
            strategies[f'RSI{k}/{level}']=momentum(k,level)
    for k in [12,20,36,48,60,96]:
        z=(C-C.rolling(k).mean())/C.rolling(k).std()
        strategies[f'BB{k}']=np.sign(z.fillna(0)).values*(abs(z)>2).values
        strategies[f'Break{k}']=(C>C.shift(1).rolling(k).max()).astype(int).values-(C<C.shift(1).rolling(k).min()).astype(int).values
        strategies[f'Trend{k}']=np.sign(C.diff(k).fillna(0)).values
    return strategies

def vr(m):
    s=pd.Series(lr[m].ravel())
    return np.array([s.rolling(k).sum().var()/(k*s.var()) for k in [2,6,12,24,36,60,96,180,240]])

def shuffled_tests(m,B=3000,global_shuffle=False):
    # Draw synthetic null paths with whole-day returns shuffled inside each quarter.
    # Rebuild the strategy at every step. This keeps within-day momentum and tests
    # whether actual *ordering* of days adds predictive value after costs.
    rng=np.random.default_rng(314)
    selected=lr[m]
    q=days[m].to_period('Q')
    groups=[np.arange(len(selected))] if global_shuffle else [np.where(q==t)[0] for t in q.unique()]
    def scores(paths):
        logs=paths.reshape(len(paths),-1)*1e-4
        prices=np.exp(np.cumsum(np.column_stack((np.zeros(len(paths)),logs)),axis=1))
        opens=pd.DataFrame(prices[:,:-1].T)
        def meas(t):
            net=t*np.expm1(logs.T)-.00025*t.diff().abs().fillna(0)
            return (net.mean()/net.std()*np.sqrt(3024)).fillna(0).values
        def e(k):
            return opens.ewm(span=k,adjust=False).mean()
        def r(k):
            delta=opens.diff()
            s=delta.ewm(alpha=1/k,adjust=False,min_periods=k).mean()
            a=delta.abs().ewm(alpha=1/k,adjust=False,min_periods=k).mean()
            return (s/a).fillna(0)
        results=[]
        for a,b in [(8,24),(12,26),(16,48),(24,96)]:
            results.append(meas(np.sign(e(a)-e(b))))
        for k in [14,21,28]:
            z=r(k)
            results.append(meas(np.sign(z)*(abs(z)>(.3 if k==28 else .4))))
        return np.column_stack(results)
    actual=scores(selected[None])[0]
    sims=[]
    for start in range(0,B,50):
        order=np.zeros((50,len(selected)),int)
        for g in groups:
            order[:,g]=g[rng.random((50,len(g))).argsort(axis=1)]
        sims.append(scores(selected[order]))
    sim=np.vstack(sims)
    norm=(sim-sim.mean(0))/sim.std(0)
    stat=(actual-sim.mean(0))/sim.std(0)
    print('Days',sum(m),'EMA8,12,16,24 RSI14,21,28')
    print('SR',actual.round(2),'null',sim.mean(0).round(2))
    print('raw',((1+(sim>=actual).sum(0))/(B+1)).round(3),'adjusted',((1+(norm.max(1)[:,None]>=stat).sum(0))/(B+1)).round(3))

if __name__=='__main__':
    t=test(grid())
    t.to_csv(ROOT/'technical_results.csv',float_format='%.5f')
    print(t.groupby(t.index.str.extract('([A-Za-z]+)',expand=False)).median().round(2).to_string())
    for m in [pre,post]:
        print('VR',vr(m).round(3))
        shuffled_tests(m)
