"""Compare the supplied alternate lot caps with v3. Run offline."""
from alternatives import *
from scipy.stats import ttest_ind

v3=proposed(.5,.5)
nodemand=slot((pub==10)*1+(pub==11)*2+(pub==13)*4,14,16)+slot(pub==12,13,16)+slot(pub==12,14,15)+slot(2*late,16,17)
balanced=slot((pub==10)*(1+demand)+(pub==11)*(2+demand)+late*(3+2*demand),14,16)+slot(pub==12,13,16)+slot((pub==12)*(1+demand),14,15)+slot(late*(2+demand),16,17)
joint=late&demand
def bigger(peak,carry):
    return v3+slot(joint*(peak-5),14,16)+slot(joint*(carry-2),16,17)
v4=bigger(8,4)
serial=clip_fill(v4,5)
options={'v3':v3,'no demand':nodemand,'balanced':balanced,'carry3':bigger(5,3),
         '6/3':bigger(6,3),'8/4':v4,'8/4 slipped':serial}

if __name__=='__main__':
    vals=R[pub==12]
    for x in [vals[:,5]+2*vals[:,6]+vals[:,7],2*(vals[:,6]+vals[:,7])]:
        print('noon mean / variance',x.mean(),x.var())
    print('noon std',vals[:,[5,7]].std(0,ddof=1))
    for mask in [alltime,pre,post,last]+blocks[5:]:
        a=R[joint&mask,6:9].sum(1)
        print('days, count, mean, std, gain count',sum(mask),len(a),a.mean(),a.std(ddof=1),sum(a>5))
    for m in [alltime,post]:
        print('late comparison',ttest_ind(R[joint&m,6:9].sum(1),R[late&~demand&m,6:9].sum(1),equal_var=False))
        print(bootstrap(options,m,B=10000).round(3).to_string())
    print('changing-equity Sharpe')
    for k,v in options.items():
        print(k,np.round([replay(v,m,clip=False)['sharpe'] for m in blocks],3), 'min',round(np.nanmin(rolling(v)),2))
    print('additional PnL per year:')
    for year in range(2022,2027):
        x=(account(v4)-account(v3)).reshape(N,12).sum(1)[y==year]
        print(year,round(x.sum()),round(np.sort(x)[:-1].sum()))
    for m in [alltime,post,last]:
        print('half-equity',sum(m),[replay(.5*v3/5,m,fraction=True,clip=b)['sharpe'] for b in [False,True]])
    print('joint triggers per 170 days',pd.Series(joint).rolling(170).sum().describe())
    for m in [ar,late]:
        z=event('PRODUCTION','after_close',False)
        for end in [8,9]:
            v=R[:,6:end].sum(1)
            print('production',sum(m&z),v[m&z].mean(),ttest_ind(v[m&z],v[m&~z],equal_var=False))
