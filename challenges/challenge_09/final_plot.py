"""Charts for the frozen blend. Earlier charts are retained for the research trail."""
from plot_results import *
def final_chart():
    frame=pd.read_csv(OUT/'live_rolling.csv',parse_dates=['end'])
    prev=pd.read_csv(OUT/'friday/rolling.csv')
    clean=pd.read_csv(OUT/'third_stress.csv')
    tests=pd.read_csv(OUT/'final_stress.csv')
    fig=sheet("Final strategy  /  Friday signal with smaller weekday trades","The equal blend removes the older energy switch. It gives up some recent median performance for lower short exposure and a higher recent floor.")
    ax=fig.add_axes([.07,.556,.855,.244])
    ax.set_title("170-day scaled Sharpe  ·  by replay end date")
    ax.plot(frame.end,prev.S2040,lw=1.4,color='#9caeb8',label='Earlier adaptive bot')
    ax.plot(frame.end,frame.S2040,lw=1.8,color=TEAL,label='Final blend')
    style(ax)
    date_axis(ax)
    ax.legend(loc='upper right',bbox_to_anchor=(1.01,1.22),ncol=2)
    ax.set_ylim(0,8)
    ax.text(pd.Timestamp('2024-08-03'),7.33,'July 2024',color=GRAY)
    ax=fig.add_axes([.075,.15,.364,.27])
    ax.set_title("Median scaled Sharpe by period")
    x=np.arange(3)
    for i,(code,label,color) in enumerate([('recent','Recent rule alone',GRAY),('clean','Symmetric',GOLD),('half4','Blend',TEAL)]):
        data=clean[clean.model==code].set_index('era').loc[['pre','post','2025'],'median'].to_numpy()
        ax.bar(x+.255*(i-1),data,width=.235,label=label,color=color)
        for j,y in enumerate(data):
            ax.text(j+.255*(i-1),y+.12,f'{y:.2f}',ha='center',fontsize=9)
    ax.set_xticks(x,['End before\nJuly 2024','Start from\nJuly 2024','Start from\nJan 2025'])
    ax.set_ylim(0,5.4)
    ax.legend(loc='upper center',ncol=3,fontsize=9,columnspacing=1)
    style(ax)
    ax=fig.add_axes([.595,.15,.326,.27])
    ax.set_title("Final blend  ·  starts from July 2024")
    table=tests.query("era=='post'").set_index('case')
    for i,name in enumerate(['both','delay','double','normal']):
        a=table.loc[name]
        color=TEAL if i==3 else GRAY
        ax.plot([a.floor,a['median']],[i,i],c=color,lw=2)
        ax.scatter([a['median']],[i],c=color,s=65,zorder=3)
        ax.text(a.floor-.11,i,f'{a.floor:.2f}',ha='right',va='center')
        ax.text(a['median']+.11,i,f"{a['median']:.2f}",va='center',weight='bold')
    ax.set_yticks(range(4),['Both stresses','One bar late','Double costs','Base case'])
    ax.grid(axis='y',visible=False)
    ax.set_xlim(.5,4.5)
    ax.set_ylim(-.55,3.55)
    ax.set_xlabel('Minimum to median scaled Sharpe')
    done(fig,'final.png','Each replay starts flat with $1 million. Bars include trading costs. Adjacent replays share 169 days. These results include data used in strategy selection.')
if __name__=='__main__':
    final_chart()
