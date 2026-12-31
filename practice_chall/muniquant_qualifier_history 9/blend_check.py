from audit import *
import io
from contextlib import redirect_stdout

def blended():
    with redirect_stdout(io.StringIO()):
        fs=rules()
    out=[]
    for w in [.25,.5,.75]:
        # perturb continuously around the equal blend
        f,alpha=generate()
        e=running((n.category=='ENERGY_COSTS')&(n.window!='after_close'),-n.sign)
        demand=running(n.category=='PHYSICAL_DEMAND',n.sign*(n.strength+.5))
        supply=running(n.category=='SUPPLY_DISRUPTION',-n.sign)
        x=.5*demand.clip(-3,1)*hourly(lag>0)+1.6*hourly((lag<0)&absent)-.45*np.tanh(before(24,30)/120)+.85*np.sign(e)*(abs(e)>=2)+.35*supply
        v=np.where(hourly(fri),np.where(hourly(absent),4,-1),((1-w)*x+w*fs['clean']).clip(-1,1))
        if w==.5:
            assert np.allclose(v,np.where(hourly(fri&absent),4,fs['half']))
            rolling(v,cap=4).to_csv(OUT/'blend_rolling.csv',index=False)
        for b in [.65,.8,.95]:
            a=rolling(v,band=b,cap=4)
            p=path(v,band=b,cap=4)
            assert abs(np.diff(p)).max()<=5
            out.append([w,b,a.iloc[:LATE-169].S2040.median(),a.iloc[LATE:].S2040.median(),a.iloc[LATE:].S2040.min(),p[hourly((np.arange(N)>=LATE)&~fri)].mean(),*a.S2040.iloc[[-341,-171,-1]]])
    df=pd.DataFrame(out,columns=['weight','band','pre','post','min_post','bias','s1','s2','s3'])
    df.to_csv(OUT/'blend_sensitivity.csv',index=False)
    print(df.round(3).to_string(index=False))

if __name__=='__main__':
    blended()
