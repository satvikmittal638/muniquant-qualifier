"""Plot the matched-horizon risk comparison and the cap decision."""
from charts import canvas, save, blue, teal, rust, gray, ink
from sizing_checks import bootstrap_equity, joint, R, post, alltime, blocks, labels, v3, v4, replay, np

def draw():
    fig,(a,b,c,d)=canvas('Does a larger late trade justify the risk?',
        'Challenge 7    /    Positive 13:xx analyst report and positive pre-open physical demand    /    33 dates, 12 since May 2025')
    a.set_title('The third hour widens the range of outcomes',loc='left')
    returns=R[joint & post,6:9].cumsum(axis=1)
    for row in returns:
        a.plot([0,1,2,3],[0,*row],lw=1,color=gray,alpha=.6)
    a.plot([0,1,2,3],[0,*returns.mean(0)],lw=3,color=teal,marker='o',label='Mean across 12 days')
    a.legend(loc='upper left')
    a.axhline(0,color=gray,lw=.8)
    a.set_xticks(range(4),['14:00','15:00','16:00','17:00'])
    a.set_ylabel('Cumulative gross return (bp)')
    b.set_title('Compare means and volatility over the same hours',loc='left')
    for off,name,values,col in [(-.16,'Mean',returns.mean(0),teal),(.16,'Standard deviation',returns.std(0,ddof=1),blue)]:
        bars=b.bar(np.arange(3)+off,values,width=.32,color=col,label=name)
        b.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    b.legend(ncol=2,fontsize=9,loc='upper left')
    b.set_xticks(range(3),['14:00–15:00','14:00–16:00','14:00–17:00'])
    b.set_ylim(0,100)
    b.set_ylabel('Basis points, May 2025 onward')
    c.set_title('The larger position lost ground in 2025',loc='left')
    for pos,off,name,col in [(v3,-.16,'V3   5 then 2 lots',teal),(v4,.16,'8 then 4 lots',blue)]:
        vals=[replay(pos,m,clip=False)['sharpe'] for m in blocks[5:]]
        bars=c.bar(np.arange(5)+off,vals,width=.32,color=col,label=name)
        c.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
    c.set_ylim(0,4.85)
    c.set_xticks(np.arange(5),labels[5:])
    c.set_ylabel('Annualized Sharpe, whole strategy')
    c.legend(loc='upper left',ncol=2,fontsize=9)
    d.set_title('The estimated gain is smaller than its uncertainty',loc='left')
    for m,off,name,col in [(alltime,-.09,'2022–26',teal),(post,.09,'May 2025 onward',blue)]:
        vals=np.array([bootstrap_equity(m,k) for k in [5,10,20]])
        d.errorbar(np.arange(3)+off,vals[:,1],yerr=np.diff(vals,axis=1).T,fmt='o',capsize=5,color=col,label=name)
    d.axhline(0,color=rust,lw=1.1,ls='--')
    d.set_ylim(-.23,.45)
    d.set_xticks(range(3),['5-day blocks','10-day blocks','20-day blocks'])
    d.set_ylabel('Sharpe change from 5/2 to 8/4')
    d.legend(loc='upper left',ncol=2,fontsize=9)
    save(fig,'cap_review.png','Top panels sum gross hourly returns. Bottom panels include fees and idle hours. Intervals show paired bootstrap medians and 95% ranges before selection adjustment.')

if __name__=='__main__': draw()
