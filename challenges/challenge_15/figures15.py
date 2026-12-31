"""Render the research figures from local results without internet access."""
from pathlib import Path
import os
from tempfile import TemporaryDirectory
cache=TemporaryDirectory()
os.environ['MPLCONFIGDIR']=cache.name
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from research15 import ROOT, base, Y, W, wd, hr, year, ix, d, r, o, c, days, train, later, simulate, combined
from robustness15 import panel,saved,forecasts,picks,moving,paired,complete
from timing15 import placebos
from contextlib import redirect_stdout
from io import StringIO

ink='#182e42'
muted='#53687c'
aqua='#007c75'
rust='#c25633'
gold='#efaa4d'
blue='#315fa3'
pale='#dbe5ed'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':muted,
    'axes.titleweight':'bold','axes.titlesize':13,'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':pale,
    'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'axes.labelpad':6,
    'grid.color':'#e1e9ef','grid.linewidth':.8,'axes.spines.left':False,'xtick.major.size':0,'ytick.major.size':0})

def sheet(title,subtitle):
    fig,axs=plt.subplots(2,2,figsize=(14,9.5))
    fig.subplots_adjust(top=.824,left=.09,right=.96,bottom=.12,hspace=.59,wspace=.39)
    fig.text(.06,.944,title,weight='bold',fontsize=22)
    fig.text(.06,.902,subtitle,color=muted,fontsize=12)
    return fig,axs.ravel()

def heading(ax,t):
    ax.set_title(t,loc='left',pad=13)
    ax.grid(axis='y')

def save(fig,name,foot):
    fig.text(.06,.025,'CHALLENGE 15     /     '+foot,color=muted,fontsize=9.5)
    fig.savefig(ROOT/name,dpi=155,facecolor='white')
    plt.close(fig)

def selection():
    fig,(a,b,cx,g)=sheet('How much survived the strategy search?',
       '519 one-lot additions   •   Direction set in 2021–23   •   2024 checked separately   •   Prices and news from challenge 15 only')
    heading(a,'A   Most early winners lost their advantage')
    a.axhline(0,color=ink,lw=1)
    a.axvline(0,color=ink,lw=.8,alpha=.6)
    chosen=saved.nlargest(52,'early_add')
    a.scatter(saved.early_add,saved.late_add,s=18,color='#8fa8c0',alpha=.56,edgecolors='none')
    z=chosen.late_add>0
    for q,col in [(chosen[~z],rust),(chosen[z],aqua)]:
        a.scatter(q.early_add,q.late_add,s=25,color=col,edgecolors='white',lw=.5)
    a.set_xlabel('Change in SR170 during 2021–23')
    a.set_ylabel('Change during 2025–26')
    a.text(.50,.19,'Top 52 early additions',transform=a.transAxes,weight='bold')
    a.text(.50,.12,'8 improved later',transform=a.transAxes,color=aqua)
    a.text(.80,.12,'44 did not',transform=a.transAxes,color=rust)
    heading(b,'B   Median change for those same 52 rules')
    vals=chosen[['early_add','check_add','late_add']].median().to_numpy()
    b.axhline(0,color=ink,lw=1)
    b.bar(range(3),vals,width=.57,color=[aqua,muted,rust])
    b.set_xticks(range(3),['2021–23','2024','2025–26'])
    b.set_ylabel('Change in SR170')
    b.set_ylim(-.125,.17)
    for j,v in enumerate(vals):
        b.text(j,v+(.012 if v>0 else -.02),f'{v:+.3f}',ha='center',weight='bold')
    heading(cx,'C   Monday’s final hour by earlier return')
    groups=[(year>=2021)&(year<2025),year>=2025]
    for j,(color,text) in enumerate([(blue,'Earlier hours up'),(rust,'Earlier hours flat or down')]):
        vals=[]
        for m in groups:
            z=m&(wd==0)&((o[11::12]>o[::12])==(j==0))
            vals.append(r[11::12][z].mean()*1e4)
        pos=np.arange(2)+(.16 if j else -.16)
        cx.bar(pos,vals,width=.30,color=color,label=text)
        for x,v in zip(pos,vals):
            cx.text(x,v-2.5,f'{v:.1f}',ha='center',weight='bold')
    cx.axhline(0,color=ink,lw=1)
    cx.set_xticks([0,1],['2021–24','2025–26'])
    cx.set_ylabel('Average 19:00 return (bp)')
    cx.set_ylim(-38,9)
    cx.legend(frameon=False,loc='upper center',ncol=2,fontsize=9)
    heading(g,'D   No clear gain in the later period')
    g.grid(False)
    g.grid(axis='x')
    g.axvline(0,color=ink,lw=1)
    m,ids=moving(later)
    ref=paired(base,m,ids)
    labels=['Mon close','Thu 14h','Analyst flip','Mon after shock','Pair +5 days']
    for j,key in enumerate(picks[:5]):
        x=paired(combined(panel[key]),m,ids)-ref
        lo,md,hi=np.percentile(x,[2.5,50,97.5])
        g.plot([lo,hi],[j,j],lw=3,color='#91aac1',solid_capstyle='round')
        g.scatter(md,j,color=blue,s=55,zorder=4)
    g.set_yticks(np.arange(5),labels)
    g.set_ylim(4.6,-.6)
    g.set_xlim(-.25,.4)
    g.set_xlabel('Change in SR170, 95% paired bootstrap interval')
    save(fig,'selection15.png','Net of 2.5 bp per side except gross returns in C. Intervals use 5,000 four-week block draws. Later years were examined in prior research.')

def risk():
    fig,(a,b,cx,g)=sheet('Which patterns repeated?',
        'Opening-hour risk, forecast calibration and the value of timing news correctly')
    heading(a,'A   Higher risk at the open in every year')
    for y in range(2022,2027):
        z=1e4*np.sqrt((r[Y==y].reshape(-1,12)**2).mean(0))
        a.plot(np.arange(8,20),z,color=[blue,'#84a7c4','#8d80b6',aqua,rust][y-2022],lw=2,label=str(y))
    a.set_ylabel('Hourly RMS return (bp)')
    a.set_xticks(np.arange(8,20))
    a.set_xlabel('Hour of the trading day')
    a.set_ylim(22,68)
    a.legend(ncol=5,loc='upper center',frameon=False,fontsize=8.5,handlelength=1.3,columnspacing=.9)
    heading(b,'B   Forecasts separated quiet and volatile days')
    rv,v5,f,avg=forecasts()
    valid=days[year>=2022]
    zs=np.array_split(valid[np.argsort(f[valid])],5)
    for j,(v,label,col) in enumerate([(f,'Forecast',blue),(rv,'Observed',aqua)]):
        val=[np.sqrt(v[z].mean())*1e4 for z in zs]
        b.bar(np.arange(5)+.17*(2*j-1),val,width=.32,color=col,label=label)
    b.set_ylim(0,62)
    b.set_xticks(range(5),['Lowest','2','3','4','Highest'])
    b.set_xlabel('Risk forecast quintile, 2022–26')
    b.set_ylabel('RMS hourly move (bp)')
    b.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
    heading(cx,'C   The early Thursday effect weakened')
    years=range(2021,2027)
    for label,feat,col in [('09:00','Thu 09h drift',rust),('14:00','Thu 14h drift',blue)]:
        v=panel[feat]
        delta=[simulate(combined(v),Y==y)['sr']-simulate(base,Y==y)['sr'] for y in years]
        cx.plot(list(years),delta,'o-',lw=2,color=col,label=label)
    cx.axhline(0,color=ink,lw=1)
    cx.axvline(2024.5,color=muted,ls='--',lw=1)
    cx.set_xticks(list(years))
    cx.set_ylim(-.18,1.1)
    cx.set_ylabel('Change in SR170')
    cx.set_xlabel('Follow the morning move until close')
    cx.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
    heading(g,'D   Actual timing versus calendar placebos')
    g.grid(False)
    g.grid(axis='x')
    with redirect_stdout(StringIO()):
        v=placebos().iloc[[0,1,2,3,5]]
    z=np.arange(len(v))
    g.hlines(z,v['late median']/1e3,v['late dollars']/1e3,color=pale,lw=4)
    g.scatter(v['late median']/1e3,z,s=46,color=muted,label='Shifted median',zorder=3)
    g.scatter(v['late dollars']/1e3,z,s=48,color=aqua,label='Actual timing',zorder=4)
    g.set_yticks(z,['Pair','Rally short','Analyst flip','Pair +5 days','Mon after shock'])
    g.set_ylim(4.6,-1.15)
    g.set_xlabel('One-lot net profit in 2025–26 (USD thousands)')
    g.legend(frameon=False,ncol=2,loc='upper center',fontsize=9)
    save(fig,'risk15.png','Forecasts use prior data only and refit each January. Timing controls rotate signals by whole weeks within each year. All results are historical.')

if __name__=='__main__':
    selection()
    risk()
