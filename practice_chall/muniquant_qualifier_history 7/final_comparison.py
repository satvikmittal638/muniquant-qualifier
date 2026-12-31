"""Plot the critique checks and selected simulation policy."""
from charts import canvas,save,teal,blue,gray,rust,timeaxis,plt
from alternatives import *

v3=proposed(.5,.5)
def draw():
    fig,(a,b,c,d)=canvas('Which changes earned a place in the bot?',
        'Challenge 7    /    Simulated historical returns    /    Whole lots, flat hours included and 2.5 bp per side')
    a.set_title('Early and late reports behave differently',loc='left')
    ix=np.arange(4)
    for m,off,col,label in [(pre,-.16,blue,'2022–24'),(post,.16,teal,'May 2025 onward')]:
        vals=[R[m&(pub==k),6:8].sum(1) for k in range(10,14)]
        a.bar(ix+off,[v.mean() for v in vals],width=.32,color=col,label=label,
              yerr=[v.std(ddof=1)/np.sqrt(len(v)) for v in vals],capsize=3,error_kw={'elinewidth':1})
    a.set_xticks(ix,['10:00','11:00','12:00','13:00'])
    a.set_ylabel('Gross 14:00–16:00 return (bp)')
    a.set_xlabel('Publication hour')
    a.set_ylim(-13,66)
    a.legend(loc='upper left',ncol=2,fontsize=9)
    b.set_title('The size of the EMA allocation matters',loc='left')
    weights=[0,5,8,12,25]
    for m,col,label in [(alltime,blue,'2022–26'),(post,teal,'May 2025 onward')]:
        values=[replay((1-w/100)*configs['C']+w/100*e,m,fraction=True,clip=False)['sharpe'] for w in weights]
        b.plot(weights,values,marker='o',lw=2,color=col,label=label)
    b.set_xticks(weights)
    b.set_xlabel('EMA weight alongside full-scale C (%)')
    b.set_ylabel('Annualized Sharpe, immediate fills')
    b.set_ylim(1.9,4.5)
    b.legend(loc='upper left',ncol=2,fontsize=9)
    c.set_title('The revised timing improved each year',loc='left')
    for pos,label,col,off in [(current,'Version 2',gray,-.165),(v3,'Version 3',teal,.165)]:
        vals=[replay(pos,m)['sharpe'] for m in blocks[5:]]
        bars=c.bar(np.arange(5)+off,vals,width=.33,color=col,label=label)
        c.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
    c.set_xticks(range(5),labels[5:])
    c.legend(ncol=2,fontsize=9,loc='upper left')
    c.set_ylim(0,4.7)
    c.set_ylabel('Annualized Sharpe')
    d.set_title('Trailing 170-day Sharpe',loc='left')
    for pos,label,col in [(current,'Version 2',gray),(v3,'Version 3',teal)]:
        p=account(pos)
        r=pd.Series(p/(1e6+p.cumsum()-p))
        w=r.rolling(2040)
        d.plot(days,(w.mean()/w.std(ddof=0)*np.sqrt(3024)).values[11::12],label=label,color=col,lw=1.7)
    timeaxis(d)
    d.set_ylim(0,5.6)
    d.legend(loc='upper left',ncol=2,fontsize=9)
    save(fig,'version_comparison.png','Bars at top left show ±1 standard error. The dashed line marks May 2025. Overlapping windows and post-selection comparisons are descriptive.')
if __name__=='__main__': draw()
