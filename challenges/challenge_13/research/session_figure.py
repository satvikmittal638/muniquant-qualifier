"""Actual account and the preselected original policy on identical prices."""
from figures import *

def plot():
    a=pd.read_csv(OUT/'realized_path.csv')
    b=pd.read_csv(OUT/'holdout_paths.csv')
    x=(a.step+1)/12
    fig=frame('Challenge 13 finished up 1.21%',
              'Cumulative simulated P&L over all 2,040 hours, including trading costs and flat periods.',6.1)
    ax=fig.add_axes([.12,.175,.76,.625])
    actual=a.equity-1e6
    for y,c,ls,name in [(actual,teal,'-','Link C · actual fills'),(b.original,blue,'--','Original bot · paper replay')]:
        ax.plot(x,y,label=name,c=c,ls=ls,lw=1.8)
        ax.scatter(170,y.iloc[-1],s=32,color=c)
        ax.text(172,y.iloc[-1],f'${y.iloc[-1]:,.0f}',va='center',color=c,weight='bold')
    ax.set_xlim(0,175)
    ax.set_xticks([0,20,40,60,80,100,120,140,160,170])
    ax.set_xlabel('Trading day')
    ax.set_ylabel('Account gain in USD')
    ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter('{x:,.0f}'))
    ax.grid(axis='y')
    ax.axhline(0,c=grey,lw=.8)
    ax.legend(loc='upper left',fontsize=10.5)
    finish(fig,'session','Challenge 13   /   The original bot was simulated after settlement. Only Link C placed orders. Starting equity was $1,000,000.')
if __name__=='__main__':plot()
