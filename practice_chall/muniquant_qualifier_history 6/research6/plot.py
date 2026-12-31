"""Render the study's two figures from audit.py outputs."""
import tempfile
import os
with tempfile.TemporaryDirectory() as cache:
    os.environ['MPLCONFIGDIR'] = cache
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt
    import matplotlib.dates as md
    from audit import OUT, T, D, E, Q, P, N, d, lag, eligible, base, candidates, bpnl, sr
    import pandas as pd
    import numpy as np

    ink,grey,blue,teal,rust,grid = '#152e46','#52677a','#3c69b0','#087f72','#be573b','#dae4e7'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,
        'axes.labelcolor':grey,'text.color':ink,'xtick.color':grey,'ytick.color':grey,
        'xtick.major.size':0,'ytick.major.size':0,'font.family':'DejaVu Sans'})
    def get(name):
        return pd.read_csv(OUT/(name+'.csv'))
    def figure(title,subtitle,idx):
        f,axs = plt.subplots(2,2,figsize=(14,9.1))
        f.subplots_adjust(left=.075,right=.963,bottom=.105,top=.774,hspace=.67,wspace=.26)
        f.text(.075,.951,'MUNIQUANT   /   CHALLENGE 6     •     HISTORICAL REPLAY',fontsize=10,weight='bold',color=teal)
        f.text(.963,.951,f'{idx:02}  /  02',ha='right',color=grey)
        f.text(.074,.899,title,fontsize=23,weight='bold')
        f.text(.075,.858,subtitle,fontsize=12,color=grey)
        return f,axs.ravel()
    def title(ax,t,caption,axis='y'):
        ax.text(0,1.17,t,fontsize=13.5,weight='bold',transform=ax.transAxes)
        ax.text(0,1.065,caption,fontsize=10,transform=ax.transAxes,color=grey)
        ax.grid(axis=axis,color=grid,linewidth=.75)
    def finish(f,note,name):
        f.text(.075,.027,note,color=grey,fontsize=9.5)
        f.savefig(OUT/(name+'.png'),dpi=148,facecolor='white')
        plt.close(f)
    def labels(ax,bars,fmt,offset=4):
        ax.bar_label(bars,labels=[fmt(v.get_height()) for v in bars],padding=offset,color=ink,fontsize=10,weight='bold')
    f,(a,b,c,g) = figure('The trade-policy signal peaks on the second day',
        'After strong negative Monday–Wednesday news, the second trading day averaged 83 basis points less than comparison days.',1)
    title(a,'Timing after publication','Mean daily market return with an event minus without one, in bp')
    gap = get('timing').query('era == -1').gap.to_numpy()
    labels(a,a.bar(np.arange(1,7),gap,color=[teal if i==1 else '#92afc2' for i in range(6)],width=.68),lambda v:f'{v:+.1f}')
    a.axhline(0,color=grey,lw=.8)
    a.set(ylim=(-110,57),xticks=np.arange(1,7),xlabel='Trading days after the after-close headline')
    title(b,'Persistence across nine blocks','Same day-two difference, in consecutive blocks of 145 trading days')
    gap2=[]
    for i in range(9):
        x=(T//145==i)&eligible
        gap2.append(D[x&Q].mean()-D[x&~Q].mean())
    labels(b,b.bar(np.arange(1,10),gap2,color=[teal]*9,width=.7),lambda v:f'{v:.0f}')
    b.set(ylim=(-132,0),xticks=np.arange(1,10),xlabel='Oldest block to newest')
    title(c,'A warning from the earlier headline rules','Trailing 170-day Sharpe, sampled weekly after trading costs')
    qs=candidates()
    ends=np.arange(170,N+1,5)
    dates=pd.to_datetime(d.date.iloc[ends-1])
    for key,col in [('Old absence rules',rust),('Running bot',teal)]:
        v=[sr(bpnl(qs[key],i-170,i)[0]) for i in ends]
        c.plot(dates,v,color=col,lw=2,label=key)
    c.axhline(0,color=grey,lw=.8)
    c.set_xlim(dates.iloc[0],dates.iloc[-1])
    c.xaxis.set_major_locator(md.YearLocator())
    c.xaxis.set_major_formatter(md.DateFormatter('%Y'))
    c.set_ylim(-4,18)
    c.legend(loc='upper right',frameon=False)
    title(g,'What the seven separate sessions earned','Net return on $1 million per 170-day replay, ending at the latest Friday')
    sess=get('running_metrics').query("strategy == 'Running bot'").iloc[-7:]
    labels(g,g.bar(np.arange(7),sess.net_pct,width=.7,color=[blue]*6+[teal]),lambda v:f'{v:.1f}%')
    g.set_xticks(np.arange(7),pd.to_datetime(sess.end).dt.strftime('%b\n%Y'))
    g.set_ylim(0,12)
    g.yaxis.set_major_formatter(mt.PercentFormatter(xmax=100,decimals=0))
    finish(f,'Challenge 6 only. Market returns are gross. Bot returns include 2.5 bp per side. Sharpe uses all hours and a √2,040 multiplier. Periods were inspected during development.','evidence')

    f,(a,b,c,g)=figure('New signals face a higher bar than a good backtest',
        'Price movement and a possible weekly rebound are worth tracking. Neither produced a clear improvement over the running bot.',2)
    title(a,'Search across 8,694 news rules','Largest absolute statistic per shuffle of three-week blocks')
    null=get('news_null').null_max
    a.hist(null,bins=35,color='#8aaabd',edgecolor='white',linewidth=.4)
    a.axvline(6.14,color=teal,lw=2.1)
    a.axvline(null.quantile(.95),color=rust,lw=1.4,ls='--')
    a.set_xlim(2.9,6.6)
    a.text(.49,.84,'95th percentile\n4.54',transform=a.transAxes,color=rust,weight='bold')
    a.text(.85,.56,'Trade policy\n6.14',transform=a.transAxes,ha='right',color=teal,weight='bold')
    a.set_xlabel('Maximum across the entire search in each of 1,999 shuffles')
    title(b,'Price movement before a short signal','Average event-day market return, in bp, by absolute 20-day log move')
    m=abs(100*np.log(P/lag(P,20,P[0])))
    masks=[(T>=20)&eligible&Q&i for i in [m<2,(m>=2)&(m<5),m>=5]]
    mean = [D[i].mean() for i in masks]
    labels(b,b.bar(np.arange(3),mean,color=[grey,blue,teal],width=.58),lambda v:f'{v:+.1f}')
    b.axhline(0,color=grey,lw=.8)
    b.set(ylim=(-120,25))
    b.set_xticks(range(3),[k+'\n'+str(x.sum())+' events' for k,x in zip(['Below 2%','2% to <5%','5% or more'],masks)])
    title(c,'Change in Sharpe versus the running bot','95% paired block-bootstrap intervals before correcting for selection','x')
    names=['Tuesday rebound','20-day cap','Add extremes','Volatility tilt','No momentum gate','Two-sided core']
    scores=get('running_metrics').query("period == 'full'").set_index('strategy').sharpe
    ci=get('running_intervals').query('start == 0 and block == 4').set_index('strategy')
    c.axvline(0,color=ink,lw=1,ls='--')
    for i,name in enumerate(names):
        lo,hi=ci.loc[name,['delta_low','delta_high']]
        color=blue if i<4 else rust
        c.plot([lo,hi],[i,i],lw=2.3,color=color)
        c.scatter(scores[name]-scores['Running bot'],i,color=color,s=50,zorder=4)
        c.text(-1.55,i-.18 if i==5 else i,name,ha='left',va='bottom' if i==5 else 'center',fontsize=9.5)
    c.set(xlim=(-1.6,.5),ylim=(5.6,-.95),yticks=[],xlabel='Negative values favor the running bot')
    title(g,'Expanding-window comparison','Sharpe on the same 870 later days, in six successive test blocks')
    x=get('walk_forward').query('end - start > 145').sort_values('sharpe')
    vals=g.barh(x.model,x.sharpe,color=[teal if n=='Running bot' else '#8aaabd' for n in x.model],height=.64)
    g.bar_label(vals,fmt='%.2f',padding=5,fontsize=10)
    g.set_xlim(0,3.9)
    g.grid(axis='y',visible=False)
    g.grid(axis='x',color=grid,lw=.75)
    finish(f,'The rule family was designed with knowledge of the history. Model fitting and grid selection used preceding blocks only. Resampling intervals do not cover a future regime change.','robustness')
