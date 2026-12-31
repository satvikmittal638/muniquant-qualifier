"""Plots of count dispersion and changes in simulated Sharpe under a one-lot overlay."""
from figures import plt, title, base, ink, muted, line, teal, blue, rust, ROOT, np, pd

counts=pd.read_csv(ROOT/'dispersion.csv')
frame=pd.read_csv(ROOT/'anchor_windows.csv')
fig=plt.figure(figsize=(12,8.6))
title(fig,'Mean reversion helps only some portfolios',
      'One-lot overlay   /   250 prior trading days   /   1.5 standard deviation entry   /   Exit at the moving mean')
grid=fig.add_gridspec(2,2,left=.08,right=.96,top=.827,bottom=.102,hspace=.52,wspace=.28,
                      height_ratios=[.78,1])
q=frame[frame.disjoint].pivot(index='day',columns='name',values='sr170')
ax=fig.add_subplot(grid[0,:])
base(ax,'A    Change in SR170 after adding mean reversion to the same bot')
for j,(a,b,c,label) in enumerate([('actual','cap5 OU250',blue,'Current five-lot bot'),
                                 ('DP36','DP36 OU250',teal,'Proposed 13-lot bot')]):
    vals=q[b]-q[a]
    x=np.arange(1,11)+(j-.5)*.33
    ax.bar(x,vals,width=.32,color=c,label=label)
ax.set(xticks=range(1,11),xticklabels=[f'W{i}' for i in range(1,11)],ylim=(-1.8,1.65),ylabel='Change in SR170')
ax.legend(loc='upper left',ncol=2,fontsize=9)
ax=fig.add_subplot(grid[1,0])
base(ax,'B    Difference across overlapping sessions')
wide=frame.pivot(index='start',columns='name',values='sr170')
for a,b,c,ls in [('actual','cap5 OU250',blue,'-'),('DP36','DP36 OU250',teal,'--')]:
    ax.plot(pd.to_datetime(wide.index),wide[b]-wide[a],color=c,ls=ls,lw=1.75)
ax.set(ylabel='Change in SR170',xlabel='Start of 170-day session')
ax=fig.add_subplot(grid[1,1])
base(ax,'C    Daily counts in 270 headline groups')
for group,label,color,marker in [('background','Other groups',muted,'o'),('other_geo','Frequent geopolitical groups',blue,'s'),
                                ('candidate','Tuesday, macro and inventory',rust,'D')]:
    g=counts[counts.group==group]
    ax.scatter(g['mean'],g.fano,s=18 if group=='background' else 29,alpha=.6 if group=='background' else .9,
               color=color,label=label,marker=marker)
ax.plot([0,1],[1,0],ls='--',lw=1,color=rust,label='Binary-count identity')
ax.set(xlabel='Mean headlines per day',ylabel='Variance / mean',ylim=(-.05,1.43))
ax.legend(loc='upper right',fontsize=8)
fig.text(.08,.022,'SR170 equals hourly Sharpe × √2,040. Windows in A are disjoint. The dashed line in C holds for every binary count series.',
         fontsize=9,color=muted)
fig.savefig(ROOT/'anchor_check.png',dpi=130)
