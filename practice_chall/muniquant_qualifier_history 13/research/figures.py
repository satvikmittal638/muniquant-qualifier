"""Static research figures. All inputs are generated from the Challenge 13 files."""
from data13 import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from robustness import core

navy='#192F48'
blue='#245DA7'
teal='#007969'
red='#AC4027'
grey='#506479'
rule='#dce4ea'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'text.color':navy,'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':grey,
    'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'grid.color':rule,
    'legend.frameon':False,'axes.titleweight':'bold','axes.titlelocation':'left',
    'axes.titlepad':12,'legend.handlelength':2,'axes.titlesize':12})

def frame(title,sub,h=7.6):
    fig=plt.figure(figsize=(11.6,h))
    fig.text(.065,.943,title,fontsize=19,weight='bold')
    fig.text(.065,.899,sub,color=grey,fontsize=11.5)
    return fig

def finish(fig,name,foot):
    fig.text(.065,.027,foot,color=grey,fontsize=9.5)
    fig.savefig(OUT/f'{name}.png',dpi=165)
    plt.close(fig)

def series():
    fig=frame('The two energy signals worked in different periods',
        'Hourly Sharpe in trailing 170-day replays, after trading costs. Each point ends on a Friday.')
    ax=fig.add_axes([.10,.54,.85,.29])
    data=pd.read_csv(OUT/'rolling.csv',parse_dates=['end'])
    for key,col,label in [('tuesday',blue,'Tuesday only'),('energy',teal,'Wed–Fri only')]:
        ax.plot(data.end,data[key],label=label,c=col,lw=2.2,ls='-' if key=='energy' else '--')
        ax.scatter(data.end.iloc[-1],data[key].iloc[-1],c=col,s=33)
        ax.text(data.end.iloc[-1]+pd.Timedelta(days=16),data[key].iloc[-1],f'{data[key].iloc[-1]:.3f}',color=col,va='center',weight='bold')
    ax.grid(axis='y')
    ax.axhline(0,color=grey,lw=.9)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_xlim(data.end.iloc[0],pd.Timestamp('2027-05-20'))
    ax.set_ylabel('Hourly Sharpe')
    ax.legend(ncols=2,loc='upper right',bbox_to_anchor=(1,1.13))
    ax=fig.add_axes([.10,.122,.85,.277])
    ax.set_title('Threshold sensitivity in three separate replays')
    cuts=np.arange(30,91)/100
    for i,color,style in [(1056,red,':'),(1226,blue,'--'),(1396,teal,'-')]:
        s=slice(i,i+170)
        sr=np.array([metrics(core(k)[s],i)['hourly_sr'] for k in cuts])
        ax.plot(cuts,sr,label=f'{D.date[i]:%b %Y} – {D.date[i+169]:%b %Y}',lw=2.3,c=color,ls=style)
        ax.scatter([.6],[sr[30]],color=color,zorder=4)
    ax.axvline(.60,c=grey,lw=1.1,alpha=.75)
    ax.axhline(0,color=grey,lw=.9)
    ax.set_xlim(.3,.90)
    ax.set_ylim(-.05,.105)
    ax.grid(axis='y')
    ax.set_ylabel('Hourly Sharpe')
    ax.set_xlabel('Minimum headline strength')
    ax.legend(loc='upper left',fontsize=9.5)
    finish(fig,'regimes','Challenge 13   /   Overlapping windows in the upper chart share observations. The lower chart uses the Wed–Fri rule alone.')

def search():
    fig=frame('How often could the search find a result this strong?',
        'For each randomized market, the search can choose the most favorable rule and time window.')
    ax=fig.add_axes([.095,.538,.84,.265])
    d=pd.read_csv(OUT/'placebos.csv')
    stats=pd.read_csv(OUT/'selection.csv')
    for k,c,label in [('fixed_340',blue,'One fixed rule over 340 days'),('best_placebo',red,'Best result in the entire search')]:
        ax.hist(d[k],bins=np.arange(0,5.55,.075),weights=np.ones(len(d))/len(d),color=c,alpha=.78,label=label)
    ax.set_xlim(0,5.35)
    ax.set_xlabel('Absolute weekly return score')
    ax.set_ylabel('Share of trials')
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.grid(axis='y')
    ax.legend(loc='upper left',fontsize=10)
    val=stats.iloc[2].observed
    ax.axvline(val,color=navy,lw=1.4)
    ax.text(val+.06,ax.get_ylim()[1]*.90,'Observed\n340 days\n4.29',color=navy,weight='bold',va='top')
    ax=fig.add_axes([.095,.134,.84,.246])
    ax.set_title('Share of randomized searches matching or exceeding the observed score')
    ax.set_ylim(0,1.12)
    ticks=np.arange(len(stats))
    bars=ax.bar(ticks,stats.all_windows_p,width=.56,color=blue)
    for index,v in enumerate(stats.all_windows_p):
        ax.text(index,max(v,.055)+.023,f'{100*v:.2f}%',ha='center',weight='bold',color=navy)
    ax.set_xticks(ticks,stats.days)
    ax.set_xlabel('Trailing trading days through December 25, 2026')
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.grid(axis='y')
    ax.axhline(.05,color=red,ls='--',lw=1)
    ax.text(4.4,.083,'5%',ha='left',color=red)
    finish(fig,'search','Challenge 13   /   3,999 weekly sign randomizations across 216,624 eligible combinations. Gross scores exclude fees. See methods.')

def compare(sharpe=False):
    fig=frame('Nine replays test the consistency of each alternative',
              'Net return on $1 million per 170-day replay. Each row uses its own positions, including zero exposure between trades.',7.0)
    if sharpe:
        plt.close(fig)
        fig=frame('Hourly Sharpe by strategy and replay',
                  'Full-path hourly returns after trading costs, including flat hours. The first two rows include the Tuesday detector.',7.4)
    col='hourly_sr' if sharpe else 'net_pct'
    paths={}
    deployed=pd.read_csv(OUT/'links_detector.csv')
    paths['Link C with detector']=deployed[deployed.rule=='C'][col].to_numpy()
    data=pd.read_csv(OUT/'variants.csv')
    for label,name in [('Original with detector','bot'),('Wed–Fri energy','primary'),('Short two lots','short two'),('Skip triple signals','no triple')]:
        paths[label]=data[data.rule==name][col].to_numpy()
    for file,series in [('intraday',[('3-day reversal','3d reversal'),('4-day Mon–Tue reversal','4d reversal'),
             ('Negative news burst','negative 3 hold 3'),('Strong news at open','open 0.65 hold 6'),('Supply fade at 18:00','supply 18')]),
             ('tech',[('12/48 crossover','xover 0.0'),('Volatility filter','xover vol 3.0'),('Donchian 60','Donchian 0.4')])]:
        a=pd.read_csv(OUT/f'{file}.csv')
        for label,name in series:
            paths[label]=a[a.name==name][col].to_numpy()
    ax=fig.add_axes([.245,.165,.71,.633])
    z=np.vstack(list(paths.values()))
    limit=.10 if sharpe else 1.60
    norm=TwoSlopeNorm(0,-limit,limit)
    cmap=LinearSegmentedColormap.from_list('returns',['#99351B','#F9F9F7','#00685F'])
    ax.imshow(z,aspect='auto',cmap=cmap,norm=norm)
    for (i,j),value in np.ndenumerate(z):
        ax.text(j,i,(f'{value:+.3f}' if sharpe else f'{value:+.2f}'),ha='center',va='center',color='white' if abs(value)>=.63*limit else navy,
                weight='bold' if i==0 else 'normal',fontsize=10)
    ax.set_yticks(range(len(paths)),list(paths))
    ax.set_xticks(range(9),[f'{D.date[i+169]:%b %y}' for i in FOLDS])
    ax.tick_params(axis='both',pad=8)
    ax.xaxis.tick_top()
    ax.axvline(5.5,lw=2,color='white')
    for y in [1.5,4.5,9.5]:ax.axhline(y,lw=2,color='white')
    if sharpe:
        fig.text(.245,.09,'Replay end dates above     /     Hourly Sharpe     /     Color saturates at ±0.10',fontsize=10,color=grey)
        finish(fig,'sharpe','Challenge 13   /   Each column spans 170 days. Entries use only news and prices already available. The first hour starts flat.')
        return
    fig.text(.245,.09,'Replay end dates above     /     All cells in %     /     Color saturates at ±1.60%',fontsize=10,color=grey)
    finish(fig,'replays','Challenge 13   /   The first five rows use the stated lot schedules. Other rows trade one lot. All rows pay 2.5 bps per side.')

if __name__=='__main__':
    series()
    search()
    compare()
    compare(True)
