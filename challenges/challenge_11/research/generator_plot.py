"""Plot the tests using only local data and offline results."""
import os,tempfile
os.environ.setdefault('MPLCONFIGDIR',os.path.join(tempfile.gettempdir(),'mq11-mpl'))
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, ticker as mt
import numpy as np
import pandas as pd
from scipy.stats import t
from deep_check import R,Y,CORE,macro,HERE
from macro_audit import periods
ink,muted,light='#122e42','#52677b','#dce4ec'
teal,orange,blue='#087a70','#bc4e1e','#4771aa'
mpl.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':muted,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':light,
                     'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0})
fig,axs=plt.subplots(2,2,figsize=(14,9))
fig.subplots_adjust(left=.095,right=.97,bottom=.11,top=.78,hspace=.63,wspace=.29)
fig.text(.055,.944,'CHALLENGE 11     /     GENERATOR AUDIT',size=11,weight='bold',color=teal)
fig.text(.055,.887,'Which patterns carry over to new trading days?',size=23,weight='bold')
fig.text(.055,.846,'The news counts give evidence of special handling. The value of a second trade depends on how much of its old effect survives.',size=12,color=muted)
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
setup(ax,'A    Pre-open production news stands out','Days with two or more strong headlines in the same group, all six years.')
a=np.arange(3)
ax.bar(a,[0,9,6],color=[orange,teal,teal],width=.48)
ax.set_xticks(a,['Positive\npre-open','Negative\npre-open','Positive\nafter close'])
ax.set_ylim(0,11)
for i,v in enumerate([0,9,6]):
    ax.text(i,v+.25,str(v),ha='center',weight='bold',color=orange if i==0 else teal)
ax.plot(0,6.829,marker='D',color=orange)
ax.annotate('Proposed model\nexpects 6.8',xy=(0,6.83),xytext=(.14,6.35),color=orange,fontsize=10)
ax=axs[0,1]
setup(ax,'B    Hourly profiles differ by signal','Share of the daily move by hour, with each group scaled to 100%.')
df=pd.read_csv(HERE/'generator_hours.csv')
for col,label,c in [('variance','Variance weights',ink),('old Thu','Early Thursday signal',teal),('recent PP','Recent production',orange)]:
    ax.plot(df.hour,100*df[col]/df[col].sum(),color=c,label=label,lw=2,marker='o' if col!='variance' else '',ms=4,ls='--' if col=='variance' else '-')
ax.set_xticks(df.hour)
ax.set_ylim(-8,27)
ax.yaxis.set_major_formatter(mt.PercentFormatter(100,decimals=0))
ax.legend(frameon=False,loc='upper right',fontsize=9,ncol=2)
ax=axs[1,0]
setup(ax,'C    The MACRO estimate is imprecise','Gross mean in bp on MACRO days without production, with 95% t intervals.','x')
for i,(name,label) in enumerate([('last170','Last 170'),('2026','2026'),('2025','2025'),('recent','Last 521')]):
    lo,hi=periods[name]
    y=Y[lo:hi][(macro&~CORE)[lo:hi]]
    mu=y.mean()
    delta=t.ppf(.975,len(y)-1)*y.std(ddof=1)/np.sqrt(len(y))
    ax.hlines(i,mu-delta,mu+delta,color=teal,lw=2)
    ax.scatter(mu,i,color=teal,s=50,zorder=3)
    ax.text(mu,i+.16,f'{mu:+.1f}',ha='center',weight='bold',color=teal)
ax.set_yticks(range(4),['Last 170','2026','2025','Last 521'])
ax.set_ylim(-.5,3.65)
ax=axs[1,1]
setup(ax,'D    How much drift would the trade need?','Share of 170-day simulations where adding MACRO raises hourly Sharpe.')
sc=pd.read_csv(HERE/'generator_scenarios.csv')
for k,c in [(10,teal),(30,blue)]:
    s=sc[sc.block==k]
    ax.plot(s.bp,100*s.win,color=c,lw=2,marker='o',label=f'{k}-day blocks')
ax.set_xticks(s.bp)
ax.set_xlabel('Assumed gross MACRO move per eligible day (bp)',labelpad=7)
ax.axhline(50,ls='--',color=muted,lw=1)
ax.set_ylim(0,100)
ax.yaxis.set_major_formatter(mt.PercentFormatter(100))
ax.legend(frameon=False,loc='upper left',fontsize=9)
fig.text(.055,.022,'The periods in C overlap. D compares 4,000 paired paths per assumption and block length. The simulation frequencies depend on the assumed drift.',size=10,color=muted)
fig.savefig(HERE/'generator_review.png',dpi=165)
