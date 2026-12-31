"""Create the two research figures from challenge 7 only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.ticker import PercentFormatter
from audit import *
from execution import replay
from technical import vr, grid

ink='#122D40'
dark='#416276'
teal='#00796F'
blue='#4166A8'
rust='#BA511C'
gray='#7D8F9F'
light='#DCE6EA'
updated=base+slot(2*late,16,17)

def canvas(title,subtitle):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
            'axes.labelcolor':dark,'xtick.color':dark,'ytick.color':dark,'axes.spines.top':False,
            'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':light,
            'legend.frameon':False,'axes.titleweight':'bold','axes.titlesize':13,'axes.titlepad':12})
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    fig.subplots_adjust(left=.068,right=.968,top=.817,bottom=.114,hspace=.5,wspace=.20)
    fig.text(.045,.946,title,weight='bold',fontsize=21)
    fig.text(.045,.905,subtitle,fontsize=12,color=dark)
    for a in axes.ravel():
        a.grid(axis='y',color=light,linewidth=.8)
        a.set_axisbelow(True)
        a.tick_params(length=0,pad=6)
        a.margins(x=.02)
    return fig,axes.ravel()

def timeaxis(a):
    a.xaxis.set_major_locator(md.YearLocator())
    a.xaxis.set_major_formatter(md.DateFormatter('%Y'))
    a.axvline(pd.Timestamp('2025-05-01'),color=rust,ls='--',lw=1.2)
    a.set_xlim(days[0],pd.Timestamp('2027-01-04'))

def save(fig,filename,caption):
    fig.text(.047,.032,caption,color=dark,fontsize=10)
    fig.savefig(ROOT/filename,dpi=155,facecolor='white')
    plt.close(fig)

def main():
    f,(a,b,c,d)=canvas('When to hold the last two lots',
           'Challenge 7    /    1,305 synthetic trading days    /    Market hours    /    2.5 basis points per side')
    a.set_title('Afternoon return by analyst publication time',loc='left')
    for mask,name,col,off in [(late,'13:00–13:59  (85 days)',teal,-.10),(ar&~late,'10:00–12:59  (274 days)',blue,.10)]:
        v=R[mask,6:11]
        a.errorbar(np.arange(14,19)+off,v.mean(0),yerr=1.96*v.std(0,ddof=1)/np.sqrt(len(v)),
                 color=col,lw=2,marker='o',label=name,capsize=3)
    a.axhspan(-.15,.15,color=ink,alpha=.6)
    a.axvspan(15.55,16.45,facecolor=teal,alpha=.08)
    a.set_xticks(range(14,19),[str(i)+':00' for i in range(14,19)])
    a.set_ylim(-17,37)
    a.legend(loc='upper left',fontsize=9,ncol=2)
    a.set_ylabel('Mean gross return (bp)')
    a.set_xlabel('Bar start')
    b.set_title('Net equity from the same $1 million start',loc='left')
    for pos,name,col in [(updated,'Updated',teal),(base,'Original',gray)]:
        curve=account(pos).cumsum()[11::12]/1e6
        b.plot(days,curve,color=col,lw=1.9,label=f'{name}   {curve[-1]:+.2%}')
    b.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    b.legend(loc='upper left')
    timeaxis(b)
    c.set_title('Trailing 170-day Sharpe including idle hours',loc='left')
    for pos,name,col in [(base,'Original',gray),(updated,'Updated',teal)]:
        pnl=account(pos)
        ret=pd.Series(pnl/(1e6+np.cumsum(pnl)-pnl))
        w=ret.rolling(2040)
        line=(w.mean()/w.std(ddof=0)*np.sqrt(3024)).values[11::12]
        c.plot(days,line,color=col,lw=1.7,label=name)
    c.set_ylim(0,5)
    c.legend(ncol=2,loc='upper left')
    timeaxis(c)
    d.set_title('Holding fewer lots limits the extra risk',loc='left')
    for m,label,col in [(pre,'2022–24',blue),(post,'May 2025 onward',teal)]:
        vals=[replay(base+slot(i*late,16,17),m)['sharpe'] for i in range(5)]
        d.plot(range(5),vals,marker='o',color=col,lw=2.4,label=label)
    d.set_xticks(range(5))
    d.set_ylim(2.35,3.6)
    d.axvspan(1.85,2.15,color=teal,alpha=.10)
    d.set_xlabel('Lots retained from 16:00 to 17:00 after a 13:xx report')
    d.legend(ncol=2,loc='upper left')
    d.set_ylabel('Annualized hourly Sharpe')
    save(f,'analyst_timing.png','Intervals show mean ± 1.96 standard errors. Dashed lines mark May 2025. Rolling windows overlap. All results use historical data.')

    f,(a,b,c,d)=canvas('Stress tests for alternative signals',
              'Challenge 7    /    May 2025 marks the comparison period after the large weekday effects faded')
    a.set_title('Old weekday rules stopped paying reliably',loc='left')
    specific=np.where(days.weekday==2,.8-geo,np.where(days.weekday==3,inv-.8,demand-.30))
    a.plot(days,pd.Series(specific*D).rolling(85).mean(),lw=1.7,color=blue)
    a.axhline(0,color=gray,lw=1)
    timeaxis(a)
    a.set_ylabel('85-day mean signed return (bp/day)')
    b.set_title('The macro short depends on recent history',loc='left')
    quarters=days.to_period('Q')
    df=pd.DataFrame({'q':quarters,'ret':D,'macro':macro})
    change=df.groupby(['q','macro']).ret.mean().unstack().dropna()
    delta=(change[True]-change[False]).iloc[-20:]
    b.bar(np.arange(len(delta)),delta,color=np.where(delta>0,blue,rust),width=.74)
    b.axhline(0,lw=1,color=gray)
    b.set_xticks(np.arange(0,20,3),[str(t) for t in delta.index[::3]],rotation=25)
    b.set_ylabel('Macro days minus other days (bp)')
    c.set_title('Multi-day variance remains elevated',loc='left')
    for m,label,col in [(pre,'2022–24',blue),(post,'May 2025 onward',teal)]:
        c.plot([2,6,12,24,36,60,96],vr(m)[:7],lw=2,color=col,marker='o',label=label)
    c.axhline(1,ls='--',color=gray)
    c.set_ylim(.9,1.82)
    c.set_xticks([2,12,24,36,60,96])
    c.set_ylabel('Variance ratio')
    c.set_xlabel('Horizon in hourly bars')
    c.legend(ncol=2,loc='upper left')
    d.set_title('Median performance across nearby settings',loc='left')
    t=test(grid())
    med=t.groupby(t.index.str.extract('([A-Za-z]+)',expand=False)).median().loc[['EMA','RSI','BB','Break','Trend']]
    for offset,m,label,col in [(-.18,'early','2022–24',blue),(.18,'post','May 2025 onward',teal)]:
        d.bar(np.arange(len(med))+offset,med[m],width=.34,color=col,label=label)
    d.set_xticks(range(5),['EMA','RSI','Bollinger','Breakout','Price trend'])
    d.set_ylabel('Annualized Sharpe, net of costs')
    d.set_ylim(-1.3,4.5)
    d.axhline(0,lw=1,color=gray)
    d.legend(ncol=2,loc='upper left')
    save(f,'signal_checks.png','Macro observations are distinct days. Technical tests use fixed lots, all idle hours and 2.5 bp per side. Signal selection used this same history.')

if __name__=='__main__':
    main()
