"""Render the upgrade comparison using saved offline experiments only."""
import os,tempfile
from pathlib import Path
cache=tempfile.TemporaryDirectory()
os.environ['MPLCONFIGDIR']=cache.name
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
import pandas as pd
import numpy as np
def load(name):
    return pd.read_csv(Path(__file__).with_name(name+'.csv'))
ink,muted,blue,green,rust,grid='#152e46','#52677a','#5875a5','#047c70','#b74d33','#dce5eb'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,
    'axes.labelcolor':muted,'text.color':ink,'xtick.color':muted,'ytick.color':muted,
    'xtick.major.size':0,'ytick.major.size':0})
fig,axes=plt.subplots(2,2,figsize=(14,9))
fig.subplots_adjust(left=.075,right=.96,bottom=.11,top=.78,hspace=.67,wspace=.27)
fig.text(.075,.94,'MUNIQUANT    /    CHALLENGE 6      •      170-DAY REPLAY',color=green,fontsize=11,weight='bold')
fig.text(.075,.89,'Does the intraday trade add value?',fontsize=22,weight='bold')
fig.text(.075,.85,'V2 improves all seven disjoint sessions. The evidence for the specific headline is weaker than the portfolio result.',fontsize=12,color=muted)
def panel(ax,heading,sub,axis='y'):
    ax.text(0,1.18,heading,fontsize=13.5,weight='bold',transform=ax.transAxes)
    ax.text(0,1.07,sub,fontsize=10,transform=ax.transAxes,color=muted)
    ax.grid(axis=axis,color=grid,lw=.8)
a,b,c,e=axes.ravel()
panel(a,'Fresh starts on every trading day','Sharpe by session end date. Adjacent windows share 169 days.')
cold=load('cold')
for name,color,legend in [('Live',blue,'V1'),('V2',green,'V2')]:
    g=cold[cold.name==name]
    a.plot(pd.to_datetime(g.end),g.sr,lw=1.4,color=color,label=legend)
a.legend(frameon=False,ncol=2,loc='lower left')
a.xaxis.set_major_locator(md.YearLocator())
a.xaxis.set_major_formatter(md.DateFormatter('%Y'))
a.set_ylim(0,5.6)
panel(b,'Profit depends on a few big trades','V2 Sharpe in each disjoint session, before and after removing winners.')
ss=load('v2_sessions').query("name=='V2'")
for dx,y,label,col in [(-.24,'sr','All',green),(0,'sr_ex3','Omit top 3',blue),(.24,'sr_ex5','Omit top 5',rust)]:
    b.bar(ss.session+dx,ss[y],.22,label=label,color=col)
b.axhline(0,color=muted,lw=.8)
b.legend(frameon=False,ncol=3,loc='upper left',fontsize=9)
b.set_ylim(-1.2,6.3)
b.set_xticks(ss.session,['Jan 23','Sep 23','May 24','Jan 25','Aug 25','Apr 26','Dec 26'],fontsize=9)
panel(c,'What if the same news came at other times?','Later period only. Same weekdays, shuffled within eight-week blocks.')
pl=load('v2_placebo').query("name=='agree'").post
c.hist(pl.iloc[1:],bins=28,color=blue,alpha=.8)
c.axvline(pl.iloc[0],color=green,lw=2.5)
c.text(pl.iloc[0]-.015,c.get_ylim()[1]*.82,'Actual  %.2f\np = .003'%pl.iloc[0],ha='right',color=green,weight='bold')
c.set_xlabel('Hourly Sharpe scaled to 2,040 bars')
c.set_ylabel('Shuffles')
panel(e,'A two-bar delay erases most of the gain','Sharpe from May 2025 onward. Dashes show twice the trading cost.')
dl=load('v2_delays').query('day==878')
for name,color,legend in [('Live',blue,'V1'),('V2',green,'V2')]:
    for cost in (2.5,5):
        g=dl[(dl.name==name)&(dl.cost==cost)]
        e.plot(g.delay,g.sr,'o-' if cost==2.5 else '--',color=color,label=legend if cost==2.5 else None,lw=2)
e.set_xticks(range(4))
e.set_xlabel('Delay in bars')
e.legend(frameon=False)
fig.text(.075,.026,'Only Challenge 6 history. Costs are 2.5 bp per side. The shuffle test covers a fixed rule. A broader 1,195-test correction gives p = .466 for the later interaction.',fontsize=9.5,color=muted)
fig.savefig(Path(__file__).with_name('upgrade.png'),dpi=135)
