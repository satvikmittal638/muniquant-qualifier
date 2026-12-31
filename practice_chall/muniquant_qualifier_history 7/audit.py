"""Causal cross-checks for challenge 7. Only loads the two original local hourly and news files."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
h = pd.read_csv(ROOT/'prices_hourly.csv', parse_dates=['timestamp']).set_index('timestamp')
n = pd.read_csv(ROOT/'news.csv', parse_dates=['timestamp','tradable_from_bar'])
n['bar'] = h.index.get_indexer(n.tradable_from_bar)
news = n[n.bar>=0].copy()
news['day'] = news.bar//12
news['pub'] = news.timestamp.dt.hour
news['positive'] = news.sentiment.eq('positive')
days=h.index[::12].normalize()
N=len(days)
hour=h.index.hour.to_numpy()
op=h.open.to_numpy()
cl=h.close.to_numpy()
C=pd.Series(op)
lr=np.log(cl/op).reshape(N,12)*1e4
R=1e4*(cl/op-1).reshape(N,12)
D=1e4*(cl[11::12]/op[::12]-1)
y=days.year.to_numpy()
pre=(y>=2022)&(y<=2024)
rec=y>=2025
post=days>=pd.Timestamp('2025-05-01')
alltime=y>=2022
last=np.arange(N)>=N-170
blocks=[alltime,pre,rec,post,last]+[y==yr for yr in range(2022,2027)]
labels=['all','early','recent','post','last','2022','2023','2024','2025','2026']
def event(cat,window,sent=None,lo=0,hi=23):
    mask=news.category.eq(cat)&news.window.eq(window)&news.pub.between(lo,hi)
    if sent is not None: mask &= news.positive.eq(sent)
    return np.bincount(news.day[mask],minlength=N)>0
ar=event('ANALYST_RESEARCH','intraday',True,10,13)
late=event('ANALYST_RESEARCH','intraday',True,13,13)
demand=event('PHYSICAL_DEMAND','pre_open',True)
geo=event('GEOPOLITICS','after_close',False)
inv=event('INVENTORIES','pre_open',True)
macro=event('MACRO','after_close')
def during(start,stop):
    return ((hour>=start)&(hour<stop)).astype(int)
def slot(mask,start=8,stop=20):
    return np.repeat(mask,12)*during(start,stop)
def ema(f,s):
    return np.sign(C.ewm(span=f,adjust=False).mean()-C.ewm(span=s,adjust=False).mean()).to_numpy()
def rsi(n):
    diff=C.diff()
    up=diff.clip(lower=0).ewm(alpha=1/n,adjust=False,min_periods=n).mean()
    avg=diff.abs().ewm(alpha=1/n,adjust=False,min_periods=n).mean()
    return (100*up/avg).fillna(50).to_numpy()
def momentum(n=14,edge=70):
    v=rsi(n)
    return (v>edge).astype(int)-(v<100-edge).astype(int)
base=slot(ar*np.minimum(5,2+2*late+2*demand),14,16)
extended=base+slot(late*(4+demand),16,17)
graded=slot(2*ar+2*late,14,16)+slot(4*late,16,17)
old=np.where(days.weekday==2,~geo,np.where(days.weekday==3,-(~inv).astype(int),demand))
expired=slot(old)
mac=-slot(macro)
def shift(a,j=1):
    return np.r_[np.zeros(j),a[:-j]] if j else a
def account(pos,cost=2.5,lag=0):
    v=shift(pos,lag)
    return 25*((cl-op)*v-abs(v-shift(v))*op*(cost/10000))
def sr(p):
    return p.mean()/p.std()*np.sqrt(3024) if p.std()>0 else np.nan
def sharpes(pos,cost=2.5,lag=0):
    pnl=account(pos,cost,lag)
    return np.array([sr(pnl[np.repeat(m,12)]) for m in blocks])
def rolling(pos,span=170):
    path=pd.Series(account(pos))
    window=path.rolling(span*12)
    return (window.mean()/window.std(ddof=0)*np.sqrt(3024)).values[11::12]
def test(grid):
    out={}
    for name,v in grid.items():
        out[name]=[*sharpes(v),sharpes(v,5)[3],sharpes(v,lag=1)[3]]
    return pd.DataFrame.from_dict(out,orient='index',columns=labels+['post2x','postLag'])
def compare():
    return {
        'live':base,'extend late':extended,'graded':graded,'late only':slot(late,14,17),
        'macro':mac,'old':expired,'EMA 12/26':ema(12,26),'EMA 16/48':ema(16,48),
        'RSI 14':momentum(),'RSI 21':momentum(21),'RSI 28':momentum(28,65),
        'extend + EMA':extended+ema(16,48),'extend + RSI':extended+momentum(),
        'extend + macro':extended+mac,'extend + both':extended+mac+momentum(),
        'C3 proxy':graded+momentum()+ema(16,48)}
if __name__=='__main__':
    print(test(compare()).round(2).to_string())
