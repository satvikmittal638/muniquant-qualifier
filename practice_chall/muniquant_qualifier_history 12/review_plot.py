"""Plot results after running critique.py > critique.txt and sizing.py > sizing.txt."""
from plots import page, label, save, ink, blue, teal, gray, red
from robustness import ROOT, N, np, resample, sharpe, coefficient, lot_path, limit
from critique import exact_pnl
from backtest import history, replay, live_strategy

def numbers(row):
    return np.fromstring(row.split('[')[1].split(']')[0],sep=' ')

def main():
    checks=(ROOT/'critique.txt').read_text().splitlines()
    sizes=(ROOT/'sizing.txt').read_text().splitlines()
    fig,(a,b,c,d)=page('Which changes hold up under stress?',
        'Challenge 12    /    Net hourly Sharpe including flat hours    /    Final settings assume two timely orders when needed')
    for paths,legend,color in [(limit(lot_path(np.zeros(N))),'Weekday only',gray),
                               (limit(lot_path(coefficient())),'Original',blue),
                               (np.array(replay(live_strategy(),list(history()),clips=2)).reshape(N,12),'Final',teal)]:
        scores=[]
        for j in range(N-1700,N,170):
            scores.append(sharpe(exact_pnl(paths,(np.arange(N)>=j)&(np.arange(N)<j+170))))
        a.plot(range(1,11),scores,'o-',lw=2,ms=5,color=color,label=legend)
    label(a,'1   The weekday rules catch up in recent blocks','Hourly Sharpe')
    a.set_xticks(range(1,11))
    a.set_xlabel('Disjoint 170-day blocks, oldest to newest')
    a.set_ylim(.032,.15)
    a.legend(ncol=3,loc='upper center',fontsize=10)
    label(b,'2   Small differences carry considerable uncertainty','Change vs original')
    b.axhline(0,lw=1,color=ink)
    for i,k in enumerate(['No variance','HL60','Wed open','Two clips','Final two clips']):
        line=next(l for l in checks if l.startswith(k+' ['))
        low,high=np.fromstring(line.split('[')[2].split(']')[0],sep=' ')
        b.plot([i,i],[low,high],lw=3,color=teal if i==4 else blue)
        b.scatter(i,(low+high)/2,color='white',edgecolors=teal if i==4 else blue,zorder=3,s=45)
    b.set_xlim(-.5,4.5)
    b.set_xticks(range(5),['No risk\nscaling','60-day\ndecay','Wed\nopen','Two\norders','All three\nchanges'])
    b.set_xlabel('95% paired intervals, 2024–26   ·   circles mark midpoints')
    label(c,'3   Faster decay helps most if production flips','Mean change vs original')
    c.axhline(0,color=ink,lw=1)
    for shift,key,legend,color in [(-.23,'HL40','40 days',red),(0,'HL60','60 days',blue),(.23,'Final two clips','Final',teal)]:
        deltas=[numbers(next(l for l in checks if l.startswith(name+' '+key+' [')))[2]
                for name in ['inverted','dead','mild','full','flip']]
        c.bar(np.arange(5)+shift,deltas,width=.21,color=color,label=legend)
    c.set_xticks(range(5),['−45','0','+40','+75','−45 to +45'])
    c.set_xlabel('Simulated production coefficient (bp)')
    c.legend(ncol=3,loc='upper left',fontsize=10)
    c.set_ylim(-.004,.019)
    label(d,'4   Larger positions rely on rapid execution','2025–26 hourly Sharpe')
    for clips,legend,color in [(8,'Instant',gray),(2,'Two orders',teal),(1,'One order',red)]:
        ys=[numbers(next(l for l in sizes if l.startswith(f'fine {cap} {min(clips,cap*2//5)} [')))[1]
            if clips!=8 or cap==5 else numbers(next(l for l in sizes if l.startswith(f'fine {cap} 8 [')))[1]
            for cap in [5,10,15,20]]
        d.plot([5,10,15,20],ys,'o-',lw=2,color=color,label=legend)
    d.set_xticks([5,10,15,20])
    d.set_xlabel('Maximum lots with scaled rounding, original signals')
    d.set_ylim(.076,.087)
    d.legend(loc='upper left',ncol=3,fontsize=10)
    save(fig,'review.png','Intervals use 6,000 paired ten-day resamples. Each scenario uses 1,200 simulated sessions. Instant rebalancing can exceed the order limit.')
if __name__=='__main__':
    main()
