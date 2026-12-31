"""Challenge 11 only. Plot quarterly results, incremental P&L and stress tests."""
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR',os.path.join(tempfile.gettempdir(),'mq11-mpl'))
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, dates as mdates, ticker as mt
import pandas as pd
import numpy as np
from transitions import DATES,event,Y,R,HERE

ink,muted,light='#112e43','#52677b','#dce4ec'
teal,orange,blue='#087a70','#c45724','#4a6aa5'
mpl.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':muted,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':light,
                     'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0})
fig,axs=plt.subplots(2,2,figsize=(14,9))
fig.subplots_adjust(left=.083,right=.97,bottom=.115,top=.765,hspace=.6,wspace=.29)
fig.text(.05,.945,'CHALLENGE 11     /     521 TRADING DAYS     /     DEC 2024 – DEC 2026',size=10,weight='bold',color=teal)
fig.text(.05,.89,'Does the rebound improve the production short?',size=23,weight='bold')
fig.text(.05,.853,'Buy on the first day without a signal after a production short. Half size uses half the requested exposure before rounding.',size=12,color=muted)
def setup(ax,title,subtitle,axis='y'):
    ax.text(0,1.145,title,transform=ax.transAxes,weight='bold',fontsize=13)
    ax.text(0,1.045,subtitle,transform=ax.transAxes,color=muted,fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color=light,lw=.75)
    if axis=='y':
        ax.axhline(0,color=muted,lw=.8)
    else:
        ax.axvline(0,color=muted,lw=.8)
ax=axs[0,0]
setup(ax,'A    Seven positive quarters, one large loss','Mean gross return in bp per rebound day. Counts below each quarter.')
sample=pd.DataFrame(dict(q=DATES.dt.to_period('Q'),day=Y,opening=R[:,0]))[event&(DATES.dt.year>=2025)]
groups=sample.groupby('q')
arr=groups.day.mean()
x=np.arange(len(arr))
ax.bar(x,arr,color=np.where(arr>=0,teal,orange),width=.6)
ax.set_xticks(x,[str(q)[2:]+'\nn='+str(n) for q,n in groups.size().items()])
ax.set_ylim(-92,155)
for i,v in enumerate(arr):
    ax.text(i,v+6 if v>=0 else v-16,f'{v:+.0f}',ha='center',size=9)
ax=axs[0,1]
setup(ax,'B    Most gains came during 2025','Cumulative extra profit vs the core bot in thousands of dollars, after fees.')
paths=pd.read_csv(HERE/'overlay_paths.csv',parse_dates=['date'])
for k,name,c in [('half staged','Half size',orange),('one lot','One lot',teal)]:
    ax.plot(paths.date,paths[k]/1000,lw=1.7,color=c,label=name)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b ’%y"))
ax.legend(frameon=False,loc='upper left',ncol=2)
ax=axs[1,0]
setup(ax,'C    The gain is uncertain','Change in hourly Sharpe with 95% paired block bootstrap intervals.','x')
table=pd.read_csv(HERE/'transition_replays.csv').set_index('rule')
for i,(key,name,color) in enumerate([('open staged','First hour',blue),('half staged','Half size',orange),('one lot','One lot',teal)]):
    row=table.loc[key]
    ax.hlines(i,row.lo,row.hi,color=color,lw=2.6)
    v=row.late-table.loc['baseline','late']
    ax.scatter(v,i,s=75,c=color,zorder=3)
    ax.text(v,i+.14,f'{v:+.4f}',ha='center',color=color,weight='bold')
ax.set_yticks(range(3),['First hour','Half size','One lot'])
ax.set_ylim(-.45,2.55)
ax.xaxis.set_major_locator(mt.MultipleLocator(.005))
ax=axs[1,1]
setup(ax,'D    Removing a quarter changes the verdict','Change in hourly Sharpe vs the core bot after omitting each quarter.')
omit=pd.read_csv(HERE/'quarter_omissions.csv')
for offset,k,label,c in [(-.18,'half staged','Half size',orange),(.18,'one lot','One lot',teal)]:
    ax.bar(x+offset,omit[k],width=.33,color=c,label=label)
ax.set_xticks(x,[s[2:] for s in omit.exclude])
ax.set_ylim(-.002,.0105)
ax.legend(frameon=False,ncol=2,loc='upper left')
fig.text(.05,.027,'Replays use one five-lot order per tick at most. The 5 bp round trip and flat hours count. The intervals do not correct for strategy selection.',size=10,color=muted)
fig.savefig(HERE/'transition_review.png',dpi=160)
