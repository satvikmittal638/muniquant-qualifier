"""Render the pre-session diagnostics from the challenge-only verification."""
from plots import page, label, save, ink, gray, blue, teal, red
from robustness import ROOT, N, d, year, np, recent, coefficient, factor, y, sharpe
from interactions import simulate
from critique import exact_pnl
from shadow import HiddenRegime
import matplotlib.dates as dates

def chart():
    fig,(a,b,c,e)=page('Where does the Bayesian model earn its advantage?',
                       'Challenge 12    /    Historical replays and 1,200 matched paths per scenario    /    Net of trading costs')
    m=HiddenRegime()
    w=np.array(m.weights)
    grid=np.array(m.grid)
    beta=[]
    for x,t in zip(factor,y):
        beta.append(w@grid)
        w=(w*(1-m.switch)+m.switch/len(grid))*np.exp(-.5*((t-x*grid)/m.sigma)**2)
        w/=w.sum()
    label(a,'1   The filters agree on the latest sign','Production coefficient (bp)')
    a.axhline(0,color=ink,lw=1)
    for x,legend,col in [(coefficient(),'120 days',gray),(coefficient(250,60),'60 days',blue),(beta,'Bayesian',teal)]:
        a.plot(d.index,x,label=legend,color=col,lw=1.55)
    a.legend(ncol=3,loc='lower left',fontsize=10)
    a.set_ylim(-82,100)
    a.xaxis.set_major_formatter(dates.DateFormatter('%Y'))
    a.xaxis.set_major_locator(dates.YearLocator())
    label(b,'2   The advantage fades in later history','Hourly Sharpe')
    lines=(ROOT/'forensic.txt').read_text().splitlines()
    for j,(name,legend,col) in enumerate([('Deployed two orders','Deployed',blue),('60 no scaling','60 days, unscaled',gray),('HMM two orders','Bayesian',teal)]):
        line=next(r for r in lines if r.startswith(name+' ['))
        vals=np.fromstring(line.split('[')[1].split(']')[0],sep=' ')
        b.plot(np.arange(4)+.16*(j-1),vals[[1,2,3,5]],'o',color=col,label=legend,ms=9)
    b.set_xticks(range(4),['2020–24','2025','2026','Last 170 days'])
    b.set_ylim(.070,.108)
    b.legend(loc='upper right',fontsize=9.5)
    label(c,'3   Removing the risk scaler depends on rounding','Sharpe change in 2025–26')
    c.axhline(0,color=ink,lw=1)
    for half,col in [(50,gray),(60,blue),(70,teal)]:
        diff=[]
        for bps in range(18,29):
            s,t=[sharpe(exact_pnl(simulate(half,bps,adj,2),recent)) for adj in (True,False)]
            diff.append(t-s)
        c.plot(range(18,29),diff,lw=2,marker='o',ms=4,color=col,label=f'{half} days')
    c.legend(ncol=3,loc='lower left',fontsize=10)
    c.set_ylim(-.010,.007)
    c.set_xticks(range(18,29))
    c.set_xlabel('Forecast basis points per lot   ·   deployed setting is 23')
    label(e,'4   A fast reversal drives the simulated gains','Bayesian minus deployed Sharpe')
    rows=[l for l in (ROOT/'scenario_filters.txt').read_text().splitlines() if l.startswith('HMM vs deployed')][:8]
    for j,row in enumerate(rows):
        mean,l,h,rate=np.fromstring(row.split('[')[1].split(']')[0],sep=' ')
        color=teal if mean>0 else red
        e.plot([j,j],[l,h],color=color,lw=2)
        e.plot(j,mean,'o',color=color,ms=7)
    e.axhline(0,color=ink,lw=1)
    e.set_xticks(range(8),['−45','0','+40','+75','Mid\nflip','Slow\nflip','−75','30-day\nflips'],fontsize=10)
    e.set_xlabel('Scenario   ·   mean and 10th to 90th percentiles')
    save(fig,'forensic.png','All comparisons here allow two timely orders. Historical periods overlap. Simulated percentiles describe variation across paths within an assumed regime.')

if __name__=='__main__':
    chart()
