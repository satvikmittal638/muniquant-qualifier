"""Charts linked in DEEP_REVIEW.md. No remote assets."""
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR',os.path.join(tempfile.gettempdir(),'mq11-mpl'))
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, dates as mdates
from matplotlib.ticker import MultipleLocator
import pandas as pd
import numpy as np
from deep_check import (CORE, LOW, Y, V, VW, P, R, N, BREAK, TEST, yr, DATES, HERE, sim,
                        VARIANTS)

ink,teal,orange,grey,div='#142f42','#097a72','#c85526','#526779','#d9e3e5'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':div,
    'axes.labelcolor':grey,'axes.titlecolor':ink,'text.color':ink,'ytick.color':grey,
    'xtick.color':grey,'ytick.major.size':0,'xtick.major.size':3,'axes.axisbelow':True,
    'axes.grid':True,'axes.grid.axis':'y','grid.color':div,'grid.linewidth':.7,
    'legend.frameon':False,'legend.fontsize':9.5,'axes.titleweight':'bold'})
def page(title,desc,number):
    fig,ax=plt.subplots(2,2,figsize=(14.5,9.5))
    fig.subplots_adjust(left=.075,right=.967,top=.797,bottom=.112,wspace=.235,hspace=.57)
    fig.text(.045,.948,'MUNIQUANT    /    11    •    HISTORICAL REPLAY',color=teal,size=10,weight='bold')
    fig.text(.956,.948,number,ha='right',color=grey,weight='bold')
    fig.text(.045,.895,title,size=21,weight='bold')
    fig.text(.045,.856,desc,size=11.2,color=grey)
    return fig,ax.ravel()
def label(a,title,desc):
    a.set_title(title,loc='left',pad=26,fontsize=13)
    a.text(0,1.037,desc,transform=a.transAxes,color=grey,size=9.3)
def finish(fig,name,footer):
    fig.text(.045,.035,footer,color=grey,size=9.2)
    fig.savefig(HERE/name,dpi=145,facecolor='white')
    plt.close(fig)

def one():
    fig,(a,b,c,d)=page("The production signal survives a change in market behavior",
        'A short position benefits when the market return is negative. Each trading day enters the analysis once.','01   /   02')
    label(a,'A   •   Annual return difference','Signal days minus other days, basis points. Bars show approximate 95% intervals.')
    for j,year in enumerate(range(2021,2027)):
        k=yr.eq(year).to_numpy()
        x,y=Y[k&CORE],Y[k&~CORE]
        gap=x.mean()-y.mean()
        err=1.96*np.sqrt(x.var(ddof=1)/len(x)+y.var(ddof=1)/len(y))
        a.errorbar(j,gap,yerr=err,fmt='o',ms=8,capsize=4,lw=2,color=teal)
        a.text(j,gap-err-5,f'{gap:.0f}',ha='center',va='top',weight='bold')
    a.axhline(0,color=ink,lw=1)
    a.set(xticks=range(6),xticklabels=[f'{i}\n{sum(CORE & (yr==i))} days' for i in range(2021,2027)],ylim=(-150,20),xlim=(-.45,5.45))
    label(b,'B   •   How precise is the cutoff?','Hourly Sharpe after costs. Just one recent day separates 0.55 and 0.60.')
    grid=np.arange(30,91,5)/100
    for lo,hi,col,tag in [(0,BREAK,grey,'First 1,045 days'),(BREAK,N,teal,'Last 521 days')]:
        b.plot(grid,[sim(lo,hi,threshold=t)[1] for t in grid],'-o',ms=4,lw=2,color=col,label=tag)
    b.axvspan(.55,.6,color=teal,alpha=.10)
    b.set_ylim(-.005,.094)
    b.axhline(0,color=ink,lw=.8)
    b.legend(loc='upper left',ncol=2)
    b.set_xlabel('Minimum headline strength')
    label(c,'C   •   Same months, randomized signal dates','4,999 rotations of signal dates within each month of the recent period.')
    phase=np.load(HERE/'phase_null.npy')
    c.hist(phase,bins=42,color='#86b9b6',edgecolor='white',lw=.25)
    observed=Y[BREAK:][CORE[BREAK:]].mean()
    c.axvline(observed,color=orange,lw=2)
    c.text(observed+2,c.get_ylim()[1]*.86,f'Observed\n{observed:.1f} bp',color=orange,weight='bold')
    c.set_xlabel('Average signal-day return in basis points')
    c.set_ylabel('Simulations')
    label(d,'D   •   Rolling 170-day performance','352 overlapping windows inside the last 521 days. Each starts with $1 million.')
    roll=pd.read_csv(HERE/'rolling_check.csv',parse_dates=['end']).iloc[BREAK:]
    for key,col,tag in [('add weak long',orange,'Add weak long'),('current',teal,'Current short')]:
        d.plot(roll.end,roll[key],color=col,lw=1.9,label=tag)
    d.set_ylim(0,.123)
    d.set_ylabel('Hourly Sharpe')
    d.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    d.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    d.legend(loc='upper left',ncol=2)
    d.set_xlabel('Window end date')
    finish(fig,'signal_review.png','Source   Challenge 11 CSV files. Panels A and C use sums of hourly returns. Panels B and D charge 2.5 bp per side. Overlapping windows share most of their observations.')

def two():
    fig,(a,b,c,d)=page("What happened when the strongest new ideas were retested",
        'The screens judge additional signals after accounting for the existing production rule. Forecasts use observations available at entry.','02   /   02')
    label(a,'A   •   A strong year can mislead','Intraday scores for the same tests in two calendar years. Each point is one test.')
    f=pd.read_csv(HERE/'intraday_scores.csv',index_col=0).dropna(subset=['2025 score','2026 score'])
    a.scatter(f['2025 score'],f['2026 score'],s=10,c=grey,alpha=.20,edgecolors='none')
    for dim in [a.axhline,a.axvline]:
        dim(0,lw=.8,c=grey)
    for key,col,tag,dx,dy in [('GEOPOLITICS negative intraday first / 1h',orange,'Geopolitics',7,12),
                               ('PHYSICAL_DEMAND negative intraday intensity / to close',teal,'Demand strength',7,-13)]:
        xy=f.loc[key,['2025 score','2026 score']].to_numpy()
        a.scatter(*xy,c=col,s=55)
        a.annotate(tag,xy,xytext=(dx,dy),textcoords='offset points',color=col,weight='bold',fontsize=9)
    a.set(xlim=(-4.2,4.2),ylim=(-3.5,3.5),xlabel='2025 score',ylabel='2026 score')
    label(b,'B   •   Forward tests on 2026','Hourly Sharpe after costs. Models were refit every 65 trading days.')
    tags=['Current','Best feature','Ridge','Extra trees']
    rows=(HERE/'feature_results.txt').read_text().splitlines()
    values=[sim(1309,N)[1]]+[float(next(r for r in rows if r.startswith(s+' incremental')).split('trades [')[1].split()[1])
                    for s in ('best feature','ridge','trees')]
    b.bar(tags,values,color=[teal,grey,grey,grey],width=.58)
    for j,s in enumerate(values):
        b.text(j,s+.002,f'{s:.4f}',ha='center',weight='bold')
    b.set_ylim(0,.068)
    b.set_ylabel('Hourly Sharpe')
    label(c,'C   •   Volatility follows a daily schedule','Hourly squared moves divided by that day’s average. One indicates a typical hour.')
    for lo,hi,col,tag in [(0,BREAK,grey,'First 1,045 days'),(BREAK,N,teal,'Last 521 days')]:
        c.plot(range(8,20),(R[lo:hi]**2/V[lo:hi,None]).mean(0),'-o',color=col,lw=2,ms=4,label=tag)
    c.axhline(1,color=ink,lw=1,ls='--')
    c.set(xticks=range(8,20),xlabel='Bar start hour',ylabel='Relative variance',ylim=(.4,1.85))
    c.legend(loc='upper right',ncol=2)
    label(d,'D   •   Execution changes the comparison','Change in hourly Sharpe vs current, last 521 days. Paired 95% intervals.')
    d.grid(False)
    d.axvline(0,c=ink,lw=1)
    names=['add weak long','early close','60% ideal','60% staged','one bar late']
    labels=['Weak long','Early exit','60% ideal','60% staged','1 bar late']
    rng=np.random.default_rng(111566)
    size=N-BREAK
    idx=(rng.integers(size,size=(4000,53,1))+np.arange(10)).reshape(4000,-1)[:,:size]%size
    for j,name in enumerate(['current']+names):
        path=sim(BREAK,N,details=True,**VARIANTS[name])[0]
        mu=path.mean(1)[idx].mean(1)
        sd=np.sqrt(((path**2).mean(1)[idx].mean(1)-mu**2)*(size*12)/(size*12-1))
        sr=path.mean()/path.std(ddof=1)
        if j==0:
            base,orig=mu/sd,sr
            continue
        lo,hi=np.quantile(mu/sd-base,[.025,.975])
        y=5-j
        col=orange if hi<0 else teal
        d.plot([lo,hi],[y,y],c=col,lw=2.4)
        d.scatter(sr-orig,y,s=48,c=col)
    d.set(yticks=range(5),yticklabels=labels[::-1],ylim=(-.6,4.6),xlim=(-.032,.025),xlabel='Change in hourly Sharpe')
    d.xaxis.set_major_locator(MultipleLocator(.01))
    finish(fig,'robustness.png','Source   Challenge 11 CSV files. Panel A uses five-day blocks. Panel D uses 4,000 paired resamples of 10-day blocks. Staged execution permits one five-lot order per bar.')

if __name__=='__main__':
    one()
    two()
