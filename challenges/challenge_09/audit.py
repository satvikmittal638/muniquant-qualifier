"""Third note. Force the recent branch throughout, split by era, evaluate simpler weekday rules."""
from friday import *
from robustness import sh

def rules():
    fs,alpha=generate()
    daily=-np.tanh(hourly(lag)/70)
    hourly_move=-np.tanh(before(24,30)/120)
    e=running((n.category=='ENERGY_COSTS')&(n.window!='after_close'),-n.sign)
    strength=running(n.category=='PHYSICAL_DEMAND',n.sign*(n.strength+.5))
    up=.5*strength.clip(-3,1)*(daily<0)
    dn=1.6*hourly((lag<0)&absent)
    cluster=.85*np.sign(e)*(abs(e)>=2)
    supply=.35*running(n.category=='SUPPLY_DISRUPTION',-n.sign)
    recent=(up+dn+.45*hourly_move+cluster+supply)
    assert np.allclose(fs['conditional'],alpha*fs['early_alone']+(1-alpha)*recent)
    price0=daily+hourly_move
    ff=hourly(fri)
    def join(p,size=3):
        return np.where(ff,np.where(hourly(absent),size,-1),p)
    clean=(price0.clip(-1,1)+(e>=2)).clip(-1,1)
    pre=running((n.category=='ENERGY_COSTS')&(n.window=='pre_open')&(n.sign<0))
    intra=running((n.category=='ENERGY_COSTS')&(n.window=='intraday')&(n.sign<0))
    print("demand negative share",np.mean(strength[~ff]<0))
    for label,cond in [('positive_energy',e>=2),('2_pre_only',(e>=2)&(intra==0)),('mixed',(e>=2)&(intra>0)&(pre==1)),('short',e<=-2)]:
        for era,m in [('all',years>=2020),('early',years<2024),('recent',years>=2024),('post',np.arange(N)>=LATE)]:
            idx=hourly(m)&~ff&cond
            rr=(r*idx).reshape(-1,12).sum(axis=1)
            rr=rr[idx.reshape(-1,12).any(axis=1)]
            print(label,era,idx.sum(),len(rr),round(r[idx].mean(),2),round(rr.mean(),2),round(stats.ttest_1samp(rr,0).statistic,2))
    for label,x in [('hourly',hourly_move),('up',up),('down',dn),('supply',supply)]:
        print(label,'gross ann',*[round(sh((r*x*(~ff))[hourly(m)])*np.sqrt(252/170),2) for m in [years<2024,years>=2024]])
    return {'deployed':join(fs['conditional'].clip(-2,2)),'recent':join(recent.clip(-2,2)),'fri':join(0),
            'weekday_recent':np.where(ff,0,recent.clip(-2,2)),
            'no_down':np.where(ff,0,(recent-dn).clip(-2,2)),
            'no_supply':np.where(ff,0,(recent-supply).clip(-2,2)),
            'price':join(price0.clip(-1,1)),'clean':join(clean),'clean4':join(clean,4),
            'clean_add':join((price0+(e>=2)).clip(-1,1)),
            'clean_extra':join(price0.clip(-1,1)+(e>=2)),
            'weekday_clean':np.where(ff,0,clean),
            'half':join((.5*recent+.5*clean).clip(-1,1)),
            'clean_mixed':join((price0.clip(-1,1)+((e>=2)&(intra>0))).clip(-1,1)),
            'clean_override':join(np.where(e>=2,1,price0.clip(-1,1)))}

def audit():
    fs=rules()
    out=[]
    for k,f in fs.items():
        p=path(f,cap=4)
        assert np.max(abs(np.diff(p)))<=5
        rr=pnl(p)[0]
        a=rolling(f,cap=4)
        early=a.iloc[:LATE-169]
        post=a.iloc[LATE:]
        ann=lambda x:sh(x)*np.sqrt(252/170)
        out.append([k,ann(rr[12*sum(years<2020):12*LATE]),ann(rr[LATE*12:]),early.S2040.median(),post.S2040.median(),
                    early.S2040.min(),post.S2040.min(),*a.S2040.iloc[[-341,-171,-1]],p[~hourly(fri)].mean(),a.drawdown.max()])
    tbl=pd.DataFrame(out,columns=['rule','early','post','med_e','med_p','min_e','min_p','s1','s2','s3','bias','dd'])
    tbl.to_csv(OUT/'third_note.csv',index=False)
    print(tbl.round(3).to_string(index=False))

if __name__=='__main__':
    audit()
