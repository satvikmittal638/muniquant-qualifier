"""Rebuild the static scientific figures after audit.py and validation.py."""
import os
from pathlib import Path
import tempfile
os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as dates
from matplotlib.ticker import FormatStrFormatter
from audit import *

ink,muted,line='#162d43','#506478','#d8e0e7'
teal,blue,rust='#007c71','#4166ac','#bf531e'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'font.size':10,'axes.labelcolor':muted,
                     'text.color':ink,'xtick.color':muted,'ytick.color':muted,'axes.titlecolor':ink,
                     'xtick.major.size':0,'ytick.major.size':0,'axes.titleweight':'bold','axes.titlepad':15,
                     'legend.frameon':False,'axes.axisbelow':True,'grid.color':line,'grid.linewidth':.65})


def title(fig,large,small):
    fig.text(.07,.962,large,ha='left',va='top',fontsize=21,weight='bold')
    fig.text(.07,.915,small,ha='left',va='top',fontsize=11,color=muted)


def base(ax,name):
    ax.set_title(name,loc='left',fontsize=12)
    ax.grid(axis='y')
    ax.axhline(0,color=muted,lw=.8)
    ax.tick_params(pad=6)


def series(ax,x,y,c,label,ls='-'):
    ax.plot(x,y,lw=1.8,color=c,label=label,ls=ls)


def signals():
    fig=plt.figure(figsize=(12,9.2))
    title(fig,'The geopolitical news effect concentrates on Tuesdays',
          'Mean price moves in basis points before trading costs   /   1,827 synthetic trading days')
    gs=fig.add_gridspec(2,2,left=.075,right=.96,top=.81,bottom=.115,hspace=.55,wspace=.22)
    ax=fig.add_subplot(gs[0,0])
    base(ax,'A    Previous evening’s positive geopolitical news')
    days=['Mon','Tue','Wed','Thu','Fri']
    ret=1e4*(D.close.values/P[1::12]-1)
    for cond,c,offset,label,mark in [(~G,teal,-.1,'Absent','o'),(G,rust,.1,'Present','s')]:
        for wd in range(5):
            x=ret[(cond&(weekday==wd))[::12]]
            ax.errorbar(wd+offset,x.mean(),1.96*x.std(ddof=1)/np.sqrt(len(x)),
                        fmt=mark,c=c,ms=7,lw=1.65,capsize=3,label=label if not wd else None)
            if wd==1:
                ax.text(wd+offset+.12,x.mean()+5,f'{x.mean():+.0f}',weight='bold',color=c)
    ax.set_xticks(range(5),days)
    ax.set(xlim=(-.55,4.5),ylim=(-75,195),ylabel='09:00 to close (bp)')
    ax.legend(loc='upper right')
    ax=fig.add_subplot(gs[0,1])
    base(ax,'B    Tuesday returns through the trading day')
    for cond,c,label,ls in [(~G,teal,'Absent · 77 days','-'),(G,rust,'Present · 288 days','--')]:
        moves=1e4*(C.reshape(-1,12)/P[::12,None]-1)
        series(ax,range(8,21),np.r_[0,moves[(T&cond)[::12]].mean(0)],c,label,ls)
    ax.set(xlim=(8,20),xticks=range(8,21,2),ylabel='From 08:00 open (bp)',xlabel='Clock hour at valuation')
    ax.legend(loc='upper left')
    ax=fig.add_subplot(gs[1,0])
    base(ax,'C    Positive macro news has a one-hour effect')
    ix=np.flatnonzero(M)
    for j in range(-2,6):
        x=R[ix+j]
        color=teal if j==0 else muted
        ax.errorbar(j,x.mean(),1.96*x.std(ddof=1)/len(x)**.5,fmt='o',ms=7,c=color,lw=1.6,capsize=3)
    ax.axhline(5,c=rust,ls='--',lw=1)
    ax.text(5.35,5.8,'5 bp round trip',color=rust,ha='right')
    ax.text(.27,13,'+12.98 bp',color=teal,weight='bold')
    ax.set(xlim=(-2.45,5.5),xticks=range(-2,6),ylabel='Mean hourly return (bp)',xlabel='Hours from first tradable bar')
    ax=fig.add_subplot(gs[1,1])
    base(ax,'D    The inventory response fades')
    for yr in range(2020,2027):
        x=forward(R,3)[V&(year==yr)]
        ax.errorbar(yr,x.mean(),1.96*x.std(ddof=1)/len(x)**.5,fmt='s',c=blue,ms=6,capsize=3,lw=1.65)
    ax.set(xticks=range(2020,2027),ylabel='Three-hour return (bp)',ylim=(-68,26))
    fig.text(.074,.027,'Whiskers show approximate 95% intervals for group means. The news samples include 630 macro and 525 inventory events.',
             fontsize=9,color=muted)
    fig.savefig(ROOT/'signals.png',dpi=155)
    plt.close(fig)


def robustness():
    fig=plt.figure(figsize=(12,9.5))
    title(fig,'Rolling results vary with the trading window',
          '332 Tuesday starts   /   170 trading days each   /   2.5 bp per side   /   5-lot cap')
    gs=fig.add_gridspec(2,2,left=.08,right=.96,top=.818,bottom=.11,hspace=.52,wspace=.26,height_ratios=[1.15,1])
    frame=pd.read_csv(ROOT/'rolling.csv',parse_dates=['end'])
    ax=fig.add_subplot(gs[0,:])
    base(ax,'A    Hourly Sharpe after costs by session end date')
    for name,c,label,ls in [('Live + inventory',rust,'Bot with inventory shorts',':'),
                            ('Pasted equal',blue,'All weekdays and macro, one lot','--'),
                            ('Live',teal,'Deployed Tuesday and macro rule','-')]:
        x=frame[frame.rule==name]
        series(ax,x.end,x.sr,c,label,ls)
    ax.legend(loc='upper left',ncol=3,fontsize=9)
    ax.set(ylim=(-.035,.218),ylabel='Hourly Sharpe',xlim=(x.end.min(),x.end.max()))
    ax.xaxis.set_major_formatter(dates.DateFormatter('%Y'))
    ax=fig.add_subplot(gs[1,0])
    base(ax,'B    Three breaks tested across candidate dates')
    for mask,vals,minimum,c,label,ls in [(V,forward(R,3),75,rust,'Inventory','-'),
                                       (M,R,90,blue,'Macro',':'),
                                       (I>=0,Y*shift(Y)/SD/shift(SD).clip(20),3120,teal,'Momentum','--')]:
        dt,score,critical=split_test(vals[mask],H.timestamp[mask],label,minimum)
        series(ax,dt,score/critical,c,label,ls)
    ax.axhline(1,ls='--',color=muted,lw=1)
    ax.text(pd.Timestamp('2021-03-01'),1.07,'5% threshold',color=muted,fontsize=9)
    ax.legend(ncol=3,fontsize=8,loc='upper left')
    ax.set(ylim=(0,2.42),ylabel='Break statistic / scan threshold')
    ax.xaxis.set_major_locator(dates.YearLocator())
    ax.xaxis.set_major_formatter(dates.DateFormatter('%Y'))
    ax=fig.add_subplot(gs[1,1])
    base(ax,'C    Whole-lot sizing sensitivity')
    frame=pd.read_csv(ROOT/'sizing.csv')
    for i,(period,data) in enumerate(frame.groupby('period')):
        values=np.sort(data.sr.to_numpy())
        ax.scatter(i+np.linspace(-.21,.21,len(values)),values,c=blue,alpha=.62,s=12)
        ax.hlines(np.median(values),i-.31,i+.31,color=ink,lw=2)
        ax.text(i,np.max(values)+.008,f'{np.median(values):.3f}',ha='center',fontsize=10,weight='bold')
    ax.set(ylabel='Hourly Sharpe',xlim=(-.48,2.48),ylim=(-.005,.14))
    ax.set_xticks([0,1,2],['2020–23','2024–25','2026'])
    fig.text(.08,.046,'Rolling windows share up to 165 days. The break scan uses 4,999 weekly sign flips per series. Sizing tests cover 75 fixed allocations.',
             fontsize=9,color=muted)
    fig.text(.08,.026,'The horizontal bars and labels in C show medians. All results come from historical simulations.',fontsize=9,color=muted)
    fig.savefig(ROOT/'robustness.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    signals()
    robustness()
