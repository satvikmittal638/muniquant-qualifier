from audit import *
from contextlib import redirect_stdout
import io

def audit_stress():
    with redirect_stdout(io.StringIO()):
        fs=rules()
    fs['half4']=np.where(hourly(fri & absent),4,fs['half'])
    # Pair the current weekday rule with the symmetric formula, one lot only.
    out=[]
    for name in ['deployed','recent','clean','clean_extra','clean4','half','half4','fri']:
        f=fs[name]
        p=path(f,cap=4)
        assert abs(np.diff(p)).max()<=5
        a=rolling(f,cap=4)
        b=rolling(f,cap=4,fee=2*FEE,delay=1)
        for k,idx in [('pre',np.arange(N)<LATE),('post',np.arange(N)>=LATE),('2025',years>=2025)]:
            ii=np.flatnonzero(idx)
            ts=slice(ii[0],ii[-1]-168)
            w=hourly(idx)
            u=pnl(p)[1]
            spread=cl-op
            # Deduct realized drift by era, then mirror it. Descriptive P&L stress only.
            shift=spread[w&hourly(~fri)].mean()
            a0=u-p*LOT*shift*hourly(~fri)
            a1=u-2*p*LOT*shift*hourly(~fri)
            out.append([k,name,a.iloc[ts].S2040.median(),a.iloc[ts].S2040.min(),b.iloc[ts].S2040.median(),b.iloc[ts].S2040.min(),
                    a.iloc[ts].drawdown.max(),sh(u[w]),sh(a0[w]),sh(a1[w]),sh(u[hourly(idx&~fri)]),p[hourly(idx&~fri)].mean()])
    d=pd.DataFrame(out,columns=['era','model','median','floor','stress','stress_floor','dd','orig','neutral','mirror','wk','bias'])
    d.to_csv(OUT/'third_stress.csv',index=False)
    print(d.sort_values(['era','model']).round(3).to_string(index=False))
if __name__=='__main__':
    audit_stress()
