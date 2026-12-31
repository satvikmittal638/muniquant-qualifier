"""Make a local checkpoint comparison from this team's own aggregate results."""
import re
from ast import literal_eval
from reconcile_log import ledger
from plots import ROOT, plt, ink, gray, blue, teal, red, light
from matplotlib.ticker import PercentFormatter, FuncFormatter


def main():
    scores=(ROOT/'shadow_results.txt').read_text()
    trades=ledger()
    fig,axs=plt.subplots(2,2,figsize=(14,9.2))
    fig.subplots_adjust(left=.083,right=.954,top=.80,bottom=.13,wspace=.27,hspace=.52)
    fig.text(.06,.953,'Challenge 12    /    Execution and model comparison',fontsize=22,weight='bold',va='top')
    fig.text(.06,.889,'Observed account values and simulated alternatives on the same 170-day path',color=gray,fontsize=13)
    a,b,c,e=axs.flat
    names=['Reconstructed from log','Original','60 no scaling','HMM two orders']
    styles=[('Logged positions',teal),('Original',gray),('60 days, unscaled',blue),('Bayesian',red)]
    data={name:[] for name in names}
    for row in scores.splitlines():
        if row.startswith('Observations '):
            k=int(row.split()[1])
        for name in names:
            if row.startswith(name+' '):
                ret,count,win,sr,dd=map(float,row[len(name):].split())
                data[name].append((k,ret,sr))
    for ax,title in zip(axs.flat,['Account return at each checkpoint','Net profit by weekday of trade entry',
                                   'Cumulative return in matched replays','Cumulative hourly Sharpe in matched replays']):
        ax.set_title(title,loc='left',pad=11)
        ax.grid(axis='y',color=light)
        ax.tick_params(pad=5)
    observations=[(int(k),literal_eval(txt)['equity']/10000-100)
                  for k,txt in re.findall(r"Observations (\d+).*?server (\{.*?\})",scores)]
    observations=[(k,v) for k,v in observations if k<2039]
    observations.append((2040,float(sum(t[1] for t in trades))/10000))
    a.plot([0]+[i for i,v in observations],[0]+[v for i,v in observations],color=teal,lw=2.5,marker='o')
    a.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=1))
    c.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=1))
    values=[float(sum(v for i,v in trades if i==j)) for j in range(5)]
    b.bar(['Mon','Tue','Wed','Thu','Fri'],values,color=[teal if t>0 else red for t in values],width=.6)
    b.axhline(0,color=ink,lw=.8)
    b.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'${x/1000:g}k' if x>=0 else f'−${-x/1000:g}k'))
    for ax in [a,c,e]:
        ax.set_xlabel('Hourly bars completed')
        ax.set_xlim(-35,2110)
        ax.set_xticks([0,510,1020,1530,2040])
    for name,(legend,color) in zip(names,styles):
        xs,ys,ss=zip(*data[name])
        for ax,y in [(c,ys),(e,ss)]:
            ax.plot(xs,y,label=legend,color=color,lw=2.6 if name==names[0] else 1.7,marker='o',ms=4)
    e.set_ylim(bottom=0)
    fig.legend(*c.get_legend_handles_labels(),ncol=4,loc='center',bbox_to_anchor=(.51,.475),fontsize=11)
    fig.text(.06,.028,'Final account value uses the fill ledger. Simulations cover 2,039 bars and use unrounded costs. Sharpe is hourly. Lines connect sparse checkpoints.',fontsize=10.5,color=gray)
    fig.savefig(ROOT/'outcome.png',dpi=120)
    plt.close(fig)


if __name__=='__main__':
    main()
