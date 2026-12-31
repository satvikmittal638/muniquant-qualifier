"""Friday rule, paired tests and fragility to fill timing / exposure changes."""
from friday import *
from robustness import sh,paired

def stress():
    fs=candidates()
    base=fs['friday_overlay']
    other=fs['conditional']
    tests={'prior':other,'friday':base,'two_long':fs['friday_overlay2'],'friday_tail':fs['friday_tail'],
           'only':fs['fri_only'],'plus_tail':fs['friday_plus_tail'],'compact':fs['friday_compact'],
           'blend':fs['friday_blend'],'simple_lag':fs['friday_lag3']}
    # Keep this comparison separate from the first corrected tests.
    import robustness
    folder=OUT/'friday'
    folder.mkdir(exist_ok=True)
    robustness.OUT=folder
    paired(tests,cap=4)
    masks={'all':np.ones(N,bool),'early':years<=2023,'post':np.arange(N)>=LATE,'recent':years>=2025}
    table=[]
    for name,f in tests.items():
        p=path(f,cap=4)
        assert np.max(abs(np.diff(p)))<=5
        u=pnl(p)[1].reshape(-1,12)
        for key,mask in masks.items():
            a=u[mask]
            d=a.sum(1)
            table.append([name,key,sh(a.ravel()),d.sum(),np.sort(d)[:-5].sum(),sh(a[~fri[mask]].ravel()) if name!='only' else 0,
                          d[fri[mask]&absent[mask]].sum(),d[fri[mask]&~absent[mask]].sum(),d[~fri[mask]].sum()])
    df=pd.DataFrame(table,columns=['name','era','S','pnl','minus5','nonfri_S','fri_long','fri_short','other'])
    print(df.query("era=='post'").round(2).to_string(index=False))
    df.to_csv(folder/'pnl.csv',index=False)
    print("Post-July, min and median S then worst DD")
    # Enter at 09 if the Thursday close tick is missed, and start flat after disconnect.
    delayed=np.where(hourly(fri)&(T%12==0),0,base)
    # Stress null: remove every bit of the edge associated with the direction of Friday.
    # The next section has no effect on live decisions.
    records=[]
    for name,f,fee,delay,b in [('main',base,FEE,0,.8),('two_long',fs['friday_overlay2'],FEE,0,.8),
                ('delay_open',delayed,FEE,0,.8),('all_delayed',base,FEE,1,.8),
                ('double',base,FEE*2,0,.8),('both',base,FEE*2,1,.8),
                ('tight',base,FEE,0,.65),('loose',base,FEE,0,.95),
                ('short2',np.where(hourly(fri&~absent),-2,base),FEE,0,.8),
                ('long_only_fri',np.where(hourly(fri&~absent),0,base),FEE,0,.8)]:
        a=rolling(f,cap=3,band=b,fee=fee,delay=delay)
        if name=='main':a.to_csv(folder/'rolling.csv',index=False)
        for era,start in [('all',0),('post',LATE),('2025+',sum(years<2025))]:
            x=a.iloc[start:]
            records.append([era,name,x.S2040.min(),x.S2040.median(),x.drawdown.max(),x.net.min(),x.net.median(),x.trades.min(),x.S2040.iloc[-1]])
    tbl=pd.DataFrame(records,columns=['era','rule','floor','median','dd','net_min','net_med','min_trades','final'])
    tbl.to_csv(folder/'stress.csv',index=False)
    print(tbl.query("era=='post' or rule=='main'").round(4).to_string(index=False))
    # Does a near-by weekday model also benefit? Use the same paired parameter variants.
    _,alpha=generate()
    orig=generate()[0]
    energy=running((n.category=="ENERGY_COSTS")&(n.window!="after_close"),-n.sign)
    demand=running(n.category=="PHYSICAL_DEMAND",n.sign*(n.strength+.5))
    supply=running(n.category=="SUPPLY_DISRUPTION",-n.sign)
    terms=np.stack([np.where(hourly(lag)>0,.5*demand.clip(-3,1),0),
                    1.6*hourly((lag<0)&absent),-.45*np.tanh(before(24,30)/120),
                    .85*np.sign(energy)*(abs(energy)>=2),.35*supply])
    rng=np.random.default_rng(90)
    out=[]
    for i in range(302):
        weights=rng.uniform(.8,1.2,len(terms))
        band=rng.uniform(.65,.95)
        if i<2:continue
        x=(alpha*orig['early_alone']+(1-alpha)*np.sum(weights[:,None]*terms,axis=0)).clip(-2,2)
        y=np.where(hourly(fri),base,x)
        dp=[pnl(path(f,band=band,cap=3))[1] for f in [x,y]]
        out.append([sh(dp[1][12*k:12*j])-sh(dp[0][12*k:12*j]) for k,j in [(0,N),(LATE,N),(1200,1657),(1657,N)]])
    var=pd.DataFrame(out,columns=['all','post','development','final'])
    var.to_csv(folder/'perturbation.csv',index=False)
    print('Fraction improving',(var>0).mean(),'Median change',var.median())

if __name__=='__main__':
    stress()
