from inference import *
from followup import *

def main():
    same=mtrade(same_day=True)
    q=tilt(same)
    qs={'Live':core,'V2':q,'Macro alone':same,'Flat only':np.where(core==0,same,core),'Allow offsets':blend(same)}
    tables(qs,'v2')
    out=[]
    for name,target in qs.items():
        for i,(l,u) in enumerate(folds()):
            out.append(dict(name=name,session=i+1,**analyse(target,l,u)))
    pd.DataFrame(out).to_csv(OUT/'v2_sessions.csv',index=False)
    paired(qs,basename='v2_paired')
    macro_grid(True)
    shuffle_macro(1999,True)
if __name__=='__main__':main()
