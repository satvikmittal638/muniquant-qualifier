"""Build the two research figures from the challenge data and test results."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from search import ROOT, N, d, year, train, valid, recent, hour, tu, we, analyst, supply, production, lr, rv, scale
from robustness import risk_models, coefficient, variants, pnl
from verify import ret

ink='#152e45'
gray='#52687a'
blue='#2158a6'
red='#bc4b30'
teal='#027967'
light='#e1e8eb'
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':light,
    'xtick.color':gray,'ytick.color':gray,'axes.labelcolor':gray,'text.color':ink,
    'axes.titlecolor':ink,'axes.titleweight':'bold','axes.titlesize':14,
    'legend.frameon':False,'figure.facecolor':'white','axes.axisbelow':True,
    'xtick.major.size':0,'ytick.major.size':0})


def page(title,note):
    fig,axs=plt.subplots(2,2,figsize=(15,10))
    fig.subplots_adjust(left=.075,right=.965,top=.827,bottom=.123,wspace=.23,hspace=.48)
    fig.text(.055,.95,title,size=23,fontweight='bold',va='top')
    fig.text(.055,.894,note,size=12,color=gray,va='top')
    for ax in axs.flat:
        ax.grid(axis='y',color=light,lw=.8)
        ax.tick_params(pad=7)
    return fig,axs.flat


def label(ax,title,y):
    ax.set_title(title,loc='left',pad=14)
    ax.set_ylabel(y,labelpad=7)


def save(fig,name,note):
    fig.text(.055,.027,note,fontsize=10.5,color=gray)
    fig.savefig(ROOT/name,dpi=155)
    plt.close(fig)


def mechanisms():
    fig,(a,b,c,e)=page('Which signals survived the change in market behaviour?',
        'Challenge 12   /   1,827 days, December 2019–December 2026   /   Historical moves before fees, in basis points')
    label(a,'Tuesday  ·  Supply disruption before the open','Mean move from 08:00 (bp)')
    for value,color,name in [(True,teal,'Positive report'),(False,red,'No positive report')]:
        z=lr[tu & (supply==value)].cumsum(axis=1)
        z=np.column_stack([np.zeros(len(z)),z])
        mid=z.mean(axis=0)
        ci=1.96*z.std(axis=0)/np.sqrt(len(z))
        a.plot(np.arange(8,21),mid,color=color,lw=2.6,label=f'{name} ({len(z)})')
        a.fill_between(np.arange(8,21),mid-ci,mid+ci,color=color,alpha=.12)
    a.axhline(0,lw=.8,color=gray)
    a.set_xticks(np.arange(8,21,2),[f'{i:02}:00' for i in range(8,21,2)])
    a.set_xlim(8,20)
    a.legend(loc='lower left',fontsize=10)
    label(b,'Wednesday  ·  First eligible analyst report','Mean move per remaining hour (bp)')
    vals=[];ci=[]
    for k in range(9,20):
        z=lr[we&(analyst==k),k-8:].mean(axis=1)
        vals.append(z.mean())
        ci.append(1.96*z.std(ddof=1)/np.sqrt(len(z)))
    b.bar(hour[1:],vals,color=[blue]*9+[red]*2,width=.7)
    b.errorbar(hour[1:],vals,yerr=ci,fmt='none',ecolor=ink,capsize=3,lw=1.2)
    b.axhline(0,lw=.8,color=gray)
    b.set_xticks(hour[1:],[f'{i:02}' for i in hour[1:]])
    b.set_xlabel('Eligible hour, market clock')
    b.text(.03,.06,'Only 27 reports qualified at 19:00',transform=b.transAxes,color=gray)
    label(c,'Production  ·  The return spread changed sign','Present minus absent (bp)')
    q=pd.Series(ret,index=d.index).groupby([d.index.to_period('Q'),production]).mean().unstack()
    diff=(q[True]-q[False]).iloc[1:]
    c.bar(np.arange(len(diff)),diff,color=[teal if y>=0 else red for y in diff],width=.8)
    c.axhline(0,lw=.8,color=gray)
    c.set_xticks(np.arange(7)*4+1.5,range(2020,2027))
    c.set_xlim(-.8,27.8)
    label(e,'Volume  ·  Quiet days preceded higher risk','Next-day normalized variance')
    v,forecast=risk_models()
    bins=np.digitize(v,np.quantile(v[train],[.2,.4,.6,.8]))
    for j,(mask,color,tag) in enumerate([(train,blue,'2020–23'),(valid,'#82a8c4','2024'),(recent,teal,'2025–26')]):
        z=[rv[mask&(bins==k)].mean() for k in range(5)]
        e.bar(np.arange(5)+(j-1)*.25,z,width=.23,color=color,label=tag)
    e.set_xticks(range(5),['Lowest','2','3','4','Highest'])
    e.set_xlabel('Prior volume quintile, adjusted for weekday')
    e.set_ylim(0,1.85)
    e.legend(loc='upper center',ncol=3,fontsize=10)
    save(fig,'patterns.png','Shading and error bars are approximate pointwise 95% intervals. The first two panels use log moves. Volume cutoffs were set using 2020–23.')


def robustness():
    fig,(a,b,c,e)=page('How much of the historical edge can we trust?',
        'Challenge 12   /   Full-path hourly Sharpe, including flat hours and 2.5 bp per side   /   Positive differences favour the alternative')
    label(a,'Rule search  ·  Discovery versus later results','2025–26 aligned score')
    scores=pd.read_csv(ROOT/'feature_scan.csv')
    a.scatter(scores.train_z,scores.recent_z,s=9,alpha=.20,color=blue,linewidth=0)
    a.scatter(scores.train_z[:9],scores.recent_z[:9],s=29,color=red,edgecolor='white',lw=.6)
    a.axvline(4.117,color=red,ls='--',lw=1.3)
    a.axhline(0,color=gray,lw=1)
    a.text(4.04,-3.7,'5% family threshold',ha='right',color=red,fontsize=10)
    a.set_xlim(0,4.3);a.set_ylim(-4.2,4.2)
    a.set_xlabel('Absolute weekly score, 2020–23')
    label(b,'Additions  ·  Change versus the selected bot','')
    table=pd.read_csv(ROOT/'ablation.csv',index_col=0)
    keys=['Smoothed volume model','Prior analyst tilt','Morning reversal','Late analyst outside Wed',
          'Simple Wednesday short','Weekdays']
    labs=['Volume sizing','Prior analyst','11:00 reversal','Late analyst','Simple Wed short','Weekdays only']
    sub=table.loc[keys]
    val=(sub['2024-26']-table.loc['Selected','2024-26']).values
    b.grid(False);b.grid(axis='x',color=light)
    b.axvline(0,color=ink,lw=1)
    b.set_xlim(-.046,.014)
    for i,(text,x,l,u) in enumerate(zip(labs,val,sub.delta_lo,sub.delta_hi)):
        b.text(-.045,i,text,ha='left',va='center',size=10)
        b.plot([l,u],[i,i],color=blue,lw=2)
        b.scatter([x],[i],color=blue,s=43,edgecolor='white',lw=1,zorder=3)
    b.set_ylim(len(keys)-.4,-.6);b.set_yticks([])
    b.set_xticks([-.02,-.01,0,.01]);b.set_xlabel('Hourly Sharpe difference, 2024–26')
    label(c,'Rolling 170-day results  ·  Same market path','Hourly Sharpe')
    paths=variants()
    for key,col in [('Weekdays',gray),('Selected',teal)]:
        returns=pnl(paths[key],year>=2020).ravel()
        roll=pd.Series(returns).rolling(2040)
        sr=(roll.mean()/roll.std()).to_numpy()[11::12]
        c.plot(d.index[year>=2020],sr,color=col,lw=1.6,label=key)
    c.xaxis.set_major_locator(mdates.YearLocator());c.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    c.set_ylim(0,.16)
    c.legend(ncol=2,fontsize=10,loc='upper right')
    c.set_xlabel('Window ending date')
    label(e,'Parameter sensitivity  ·  60 configurations','Hourly Sharpe, 2025–26')
    grid=pd.read_csv(ROOT/'sensitivity.csv')
    for j,k in enumerate([18,23,28]):
        sub=grid[grid.bps==k]
        e.scatter(sub.days+(j-1)*10,sub.recent,s=35,color=[blue,teal,'#a06528'][j],alpha=.75,
                  label=f'{k} bp per lot')
    e.axhline(table.loc['Selected','recent'],ls='--',lw=1,color=ink)
    e.set_ylim(.073,.092);e.set_xticks([120,180,250,360]);e.set_xlabel('Maximum estimation history (trading days)')
    e.legend(ncol=3,loc='upper center',fontsize=9.8)
    save(fig,'robustness.png','Intervals use 6,000 paired ten-day block resamples. Rolling windows overlap. The rule search is exploratory, and the later periods were previously inspected.')


if __name__=='__main__':
    mechanisms()
    robustness()
