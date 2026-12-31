"""One follow-up simplification after the ablation study. Retrospective."""
from robustness import *
from backtest import describe

def assess():
    base,alpha=generate()
    score=base['conditional']
    no_supply=score-(1-alpha)*.35*running(n.category=='SUPPLY_DISRUPTION',-n.sign)
    tests={'deployed':score,'remove_supply':no_supply}
    p=[]
    summary=[]
    for rule,f in tests.items():
        a=pnl(path(f))[1]
        p.append(a[12*LATE:].reshape(-1,12))
        print(rule,'continuous',np.round([sh(a[12*i:12*j]) for i,j in [(LATE,N),(1200,1657),(1657,N)]],3))
        for band in [.65,.8,.95]:
            for fee,delay in [(FEE,0),(2*FEE,0),(FEE,1),(2*FEE,1)]:
                frame=rolling(f,band,fee,delay).iloc[LATE:]
                summary.append([rule,band,fee,delay,frame.S2040.min(),frame.S2040.quantile(.1),frame.S2040.median(),frame.S2040.iloc[-1]])
    df=pd.DataFrame(summary,columns=['rule','band','fee','delay','min','p10','median','last'])
    print(df.round({'min':2,'p10':2,'median':2,'last':2}).to_string(index=False))
    df.to_csv(OUT/'supply_test.csv',index=False)
    rng=np.random.default_rng(924)
    m=len(p[0])
    sims=[]
    for _ in range(50):
        idx=rng.integers(0,m,(100,(m+14)//15))
        seq=((idx[:,:,None]+np.arange(15))%m).reshape(100,-1)[:,:m]
        vals=[sh(v[seq].reshape(100,-1)) for v in p]
        sims.extend(vals[1]-vals[0])
    print('remove supply change, 15 day blocks',np.quantile(sims,[.025,.5,.975]))

if __name__=='__main__':
    assess()
