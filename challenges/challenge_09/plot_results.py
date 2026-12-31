"""Generate the Challenge 9 figures from research.py, compare.py and forward_test.py."""
from research import OUT, pd, np, plt, D, N, acf, days, LATE
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter

NAVY,TEAL,RED,GRAY,GRAY2,GOLD='#132c42','#007c78','#ba4a32','#566b78','#dce6eb','#ba7a10'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':GRAY2,'axes.labelcolor':GRAY,'text.color':NAVY,'font.size':10.5,
                     'xtick.color':GRAY,'ytick.color':GRAY,'axes.titleweight':'bold','axes.titlelocation':'left',
                     'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':8,'ytick.major.pad':7,
                     'axes.grid':True,'grid.color':GRAY2,'grid.linewidth':.65,'axes.axisbelow':True,
                     'axes.titlepad':14,'axes.titlesize':13,'legend.frameon':False,'lines.linewidth':2})
def sheet(head,subtitle):
    fig=plt.figure(figsize=(14.5,10),facecolor='white')
    fig.text(.065,.949,head,fontsize=22,weight='bold',ha='left')
    fig.text(.065,.914,subtitle,color=GRAY,fontsize=12)
    fig.text(.935,.959,'muniQuant     /     09',ha='right',weight='bold',color=TEAL,fontsize=12)
    return fig
def done(fig,name,caption):
    fig.text(.065,.036,caption,color=GRAY,fontsize=10)
    fig.savefig(OUT/name,dpi=160)
    plt.close(fig)
def style(ax):
    ax.grid(axis='x',visible=False)
    ax.axhline(0,color=NAVY,linewidth=.9,zorder=1)
def date_axis(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_xlim(pd.Timestamp('2020-08-01'),pd.Timestamp('2026-12-29'))
    ax.axvline(days.iloc[LATE],color=GRAY,lw=1,ls='--')
    ax.margins(x=0)
def evidence():
    f=pd.read_csv(OUT/'energy_half_year.csv').iloc[1:]
    fig=sheet("Which patterns held up?", "The energy effect faded in mid-2024. Friday returns explain much of the pooled demand effect shown below.")
    ax=fig.add_axes([.068,.577,.864,.245])
    ax.set_title("Six-hour return after negative intraday energy news  ·  basis points")
    x=np.arange(len(f))
    ax.bar(x,f['mean'],color=[TEAL]*9+[RED]*5,width=.66)
    ax.errorbar(x,f['mean'],yerr=1.96*f.se,fmt='none',ecolor=NAVY,lw=1.1,capsize=3)
    ax.axvline(8.5,color=GRAY,lw=1,ls='--')
    ax.set_xticks(x,[v.replace(' ','\n') for v in f.half])
    ax.text(.99,.95,"Gross mean and nominal 95% interval",ha='right',va='top',transform=ax.transAxes,color=GRAY)
    ax.set_xlim(-.7,len(x)-.3)
    style(ax)
    ax=fig.add_axes([.068,.137,.386,.306])
    ax.set_title("Daily return autocorrelation  ·  full history")
    lags=np.arange(1,17)
    vals=[acf(D,i) for i in lags]
    ax.bar(lags,vals,color=[TEAL if i==3 else '#8ca9b5' for i in lags])
    ax.set_xticks(lags)
    style(ax)
    ax.set_ylim(-.128,.098)
    ax.set_xlabel("Lag in trading days")
    for k in [3,8,12]:
        ax.text(k,vals[k-1]+.005*np.sign(vals[k-1]),f'{vals[k-1]:+.3f}',va='bottom' if vals[k-1]>0 else 'top',ha='center',fontsize=10,weight='bold')
    ax=fig.add_axes([.544,.137,.388,.306])
    ax.set_title("Average daily return  ·  last 627 days, bps")
    z=pd.read_csv(OUT/'lag3_absent.csv').query('era=="recent" and lag_dir!=0')
    for j,(flag,name,col) in enumerate([(True,"No negative demand news",TEAL),(False,"Negative demand news",RED)]):
        part=z[z.absent==flag].sort_values('lag_dir')
        vals=part.raw.to_numpy()
        x=np.arange(2)+(.34*j-.17)
        ax.bar(x,vals,width=.32,color=col,label=name)
        for x1,val,n in zip(x,vals,part.n):
            ax.text(x1,val+np.sign(val)*3,f'{val:+.1f}\n(n={n})',ha='center',va='bottom' if val>0 else 'top',fontsize=10)
    ax.legend(loc="upper right",fontsize=10)
    ax.set_xticks([0,1],["Down three days ago","Up three days ago"])
    ax.set_ylim(-52,81)
    style(ax)
    done(fig,"signals.png","Demand is measured after the preceding close. Returns are descriptive and before trading costs. Each half-year uses the first legally tradable bar.")
def robustness():
    df=pd.read_csv(OUT/'windows.csv',parse_dates=['end'])
    data=pd.read_csv(OUT/'friday/rolling.csv',parse_dates=['end'])
    df['friday']=data.S2040
    fig=sheet("Rolling 170-day results", "All 1,658 starts use USD 1 million, whole lots, flat first bars and a charge of 2.5 basis points per side unless indicated.")
    ax=fig.add_axes([.068,.555,.864,.255])
    ax.set_title("Hourly Sharpe × √2,040  ·  by session end date")
    for col,label,c,w in [('energy_intraday','Single energy headline',RED,1.25),('conditional','Previous model',GRAY,1.2),('friday','Friday + weekdays',TEAL,2)]:
        ax.plot(df.end,df[col],label=label,color=c,lw=w)
    style(ax)
    date_axis(ax)
    ax.legend(ncol=3,loc='upper right',bbox_to_anchor=(1.01,1.185))
    ax.set_ylim(-2,9.5)
    ax.text(pd.Timestamp('2024-08-01'),7.5,'July 2024',fontsize=10,color=GRAY)
    ax=fig.add_axes([.068,.134,.405,.296])
    ax.set_title("Net return after costs")
    ax.fill_between(df.end,0,data.net,color=TEAL,alpha=.15)
    ax.plot(df.end,data.net,color=TEAL,lw=1.6)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    ax.set_ylim(0,data.net.max()*1.09)
    style(ax)
    date_axis(ax)
    ax=fig.add_axes([.576,.134,.356,.296])
    ax.set_title("Stress tests  ·  starts from January 2025")
    g=pd.read_csv(OUT/'friday/stress.csv').query('era=="2025+"').set_index('rule')
    for j,k in enumerate(['both','all_delayed','double','two_long','main']):
        a=g.loc[k]; color=TEAL if k=='main' else GRAY
        ax.plot([a.floor,a['median']],[j,j],color=color,lw=2)
        ax.scatter([a['median']],[j],s=70,zorder=3,color=color)
        ax.text(a['median']+.12,j,f"{a['median']:.2f}",ha='left',va='center',weight='bold')
    ax.set_yticks(range(5),['Both stresses','One bar late','Double costs','Two lots long','Deployed'],fontsize=9.5)
    ax.set_xlim(0,5.25)
    ax.set_ylim(-.55,4.55)
    ax.grid(axis='y',visible=False)
    ax.set_xlabel('Scaled Sharpe from minimum to median')
    ax.axvline(0,color=NAVY,lw=.8)
    done(fig,'rolling.png','Overlapping sessions share up to 169 days. The final strategy uses information from this history, including the last window. These are retrospective tests.')

def validation():
    fig=sheet("How much of the edge survived?", "The Friday effect was consistent across eras. The improvement over the previous bot is much less certain.")
    ax=fig.add_axes([.165,.58,.285,.22])
    ax.set_title("Friday spread by period")
    d=pd.read_csv(OUT/'friday_weekdays.csv')
    d=d[(d.day=='Fri')&d.era.isin(['full','early','late'])]
    ax.errorbar(d.spread,range(3),xerr=1.96*d.spread/d.t,color=TEAL,fmt='none',lw=2,capsize=4)
    ax.scatter(d.spread,range(3),s=52,color=TEAL)
    ax.axvline(0,color=NAVY,lw=.9)
    ax.set_yticks(range(3),['Pooled','Through 2023','2024 onward'])
    ax.grid(axis='y',visible=False)
    ax.set_ylim(-.35,2.35)
    ax.set_xlabel("Absent minus present, bps")
    ax=fig.add_axes([.626,.58,.30,.22])
    ax.set_title("New bot minus previous bot")
    t=pd.read_csv(OUT/'friday/challengers.csv').query('strategy=="friday"')
    for j,(_,row) in enumerate(t.iterrows()):
        ax.plot([row.lower,row.upper],[j,j],lw=2,color=GRAY)
        ax.scatter(row.delta,j,s=52,color=TEAL,zorder=5)
    ax.set_yticks(range(3),['5-day blocks','15-day blocks','30-day blocks'])
    ax.axvline(0,color=NAVY,lw=.9)
    ax.grid(axis='y',visible=False)
    ax.set_ylim(-.35,2.35)
    ax.set_xlabel('Difference in scaled Sharpe using hourly P&L')
    ax=fig.add_axes([.095,.14,.83,.23])
    ax.set_title('Ten non-overlapping 170-day replays  ·  scaled Sharpe after costs')
    d=pd.read_csv(OUT/'friday_series.csv',parse_dates=['end']).iloc[127::170]
    for i,(col,color,lab) in enumerate([('conditional','#a5b6bf','Previous bot'),('friday_overlay',TEAL,'New bot')]):
        ax.bar(np.arange(10)+.34*(i-.5),d[col],width=.33,color=color,label=lab)
    ax.set_xticks(range(10),d.end.dt.strftime('%b %Y'))
    ax.set_ylim(0,8.1)
    ax.set_xlabel('End of replay')
    ax.legend(ncol=2,loc='upper right',bbox_to_anchor=(1.02,1.25))
    style(ax)
    done(fig,'validation.png','Intervals are nominal 95% estimates. Left uses Welch standard errors. Right uses 5,000 paired block samples from July 2024 onward. Selection adds uncertainty.')


def friday_plot():
    from friday import absent, fri, R, years
    fig=sheet("The Thursday evening signal","Friday returns differ sharply depending on whether a negative physical-demand headline appeared after Thursday’s close.")
    d=pd.read_csv(OUT/'friday_weekdays.csv')
    w=d.query("era=='full' and day!='Mon-Thu'")
    by=d[(d.day=='Fri')&d.era.isin([str(i) for i in range(2020,2027)])]
    ax=fig.add_axes([.07,.55,.86,.26])
    ax.set_title('Mean open-to-close return by trading day  ·  bps')
    for k,lab,sign,color in [('a','Absent',-1,TEAL),('p','Present',1,RED)]:
        x=np.arange(5)+sign*.176
        v=w['mean_'+k]
        ax.bar(x,v,color=color,width=.34,label=lab)
        for h,m in zip(x,v):
            ax.text(h,m+np.sign(m)*6,f'{m:+.1f}',ha='center',va='bottom' if m>0 else 'top',weight='bold')
    ax.legend(loc='upper left',ncol=2)
    ax.set_xticks(range(5),w.day)
    ax.set_ylim(-68,200)
    style(ax)
    ax=fig.add_axes([.07,.148,.385,.278])
    ax.set_title("Friday returns by year  ·  bps")
    for k,lab,sign,color in [('a','Absent',-1,TEAL),('p','Present',1,RED)]:
        ax.bar(np.arange(7)+sign*.176,by['mean_'+k],color=color,width=.34,label=lab)
    ax.set_xticks(range(7),by.era)
    style(ax)
    ax=fig.add_axes([.542,.148,.388,.278])
    ax.set_title("Average Friday path  ·  cumulative bps")
    for mask,lab,col in [(absent,'Absent',TEAL),(~absent,'Present',RED)]:
        for sub,ls in [(years<=2023,'--'),(years>=2024,'-')]:
            arr=R[fri&mask&sub]
            avg=np.expm1(arr.cumsum(1)/1e4).mean(0)*1e4
            ax.plot(np.arange(8,21),np.r_[0,avg],color=col,ls=ls,lw=2.4)
    ax.set_xticks(np.arange(8,21,2),[f'{i:02d}:00' for i in range(8,21,2)])
    ax.set_ylim(-65,195)
    ax.text(.02,.95,'Dashed through 2023',transform=ax.transAxes,va='top',color=GRAY)
    ax.text(.02,.86,'Solid from 2024',transform=ax.transAxes,va='top',color=GRAY)
    style(ax)
    done(fig,'friday.png','Of 365 Fridays, 79 had no qualifying headline and 286 had one. The 71 positive absent Fridays include all eight in 2025. Returns exclude transaction costs.')

if __name__=='__main__':
    evidence()
    robustness()
    validation()
    friday_plot()
