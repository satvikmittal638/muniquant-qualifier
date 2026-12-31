"""One live trader and an end-of-session, no-orders comparison. Save only aggregate metrics."""
from collections import defaultdict
from getpass import getpass
import json
import math
import time
import sys

from my_bot import Client, QualifierClient, ROOT, history, seed, stamp, trade_stream, following
from backtest import replay, sharpe, SESSION


class Observed(QualifierClient):
    def __init__(self, url, key):
        super().__init__(url, key)
        self.checked = self.mismatched = 0
        self.signal_step = None
        self.tape = []
        self.times = []

    def stream(self):
        for msg in super().stream():
            if msg.get("type") in ("tick", "snapshot"):
                self.tape.append((msg.get("type"), (msg.get("qualifier") or {}).get("bar"),
                                  msg.get("mid"), msg.get("news") or [], msg.get("recovered")))
            self.signal_step = msg.get("step")
            yield msg

    def order(self, side, qty):
        t = time.monotonic()
        response = super().order(side, qty)
        self.times.append(time.monotonic()-t)
        if len(self.times)==1:
            print("First order response fields", sorted(response), "seconds", round(self.times[0],3))
        fills=response.get("fills") or []
        if isinstance(fills,list) and fills and isinstance(fills[0],dict):
            fill=fills[0]
            if len(self.times)==1:
                print("Fill fields",sorted(fill))
            if isinstance(fill.get("step"),int) and self.signal_step is not None:
                self.checked+=1
                self.mismatched+=fill["step"]!=self.signal_step
        return response


def compare_tape(rows, news, tape):
    # Never called on a live order path. Validate feed continuity before replaying.
    prior = len(rows)
    rows = list(rows)
    news = defaultdict(list,{k:list(v) for k,v in news.items()})
    nxt = following(rows[-1]["timestamp"])
    for kind, bar, mid, batch, recovered in tape:
        for item in batch:
            if isinstance(item,dict):
                news[stamp(item.get("tradable_from_bar"))].append(item)
        if kind != "tick":
            continue
        if not recovered and stamp(bar)!=nxt:
            return {"error":"incomplete clock"}
        rows.append(dict(timestamp=nxt,open=rows[-1]["close"],close=float(mid)))
        nxt = following(nxt)
    if len(rows)-prior != SESSION:
        return {"error":"incomplete feed"}
    result={}
    for mode in ["blend","adaptive","conditional","incumbent","initial"]:
        x=replay(rows,news,prior,mode=mode)
        result[mode]=dict(net=x.growth,trades=len(x.trades),wins=sum(v>0 for v in x.trades),
                          actions=x.actions,max_drawdown=x.drawdown,hourly_sharpe=sharpe(x.returns),
                          S2040=math.sqrt(SESSION)*sharpe(x.returns),early_weight=x.weight)
    return result


def live(url, key):
    rows, news = history()
    bot = seed(rows,news)
    for item in news.get(bot.next,()):
        bot.on_headline(item)
    with Observed(url,key) as c:
        trade_stream(c,bot)
        a = c.account()
        print("Account fields",sorted(a))
        for field in ["history","trades"]:
            v=a.get(field)
            if isinstance(v,list) and v and isinstance(v[0],dict):
                print(field,len(v),sorted(v[0]))
        

        metrics = {k:a.get(k) for k in ("equity","position","completed_trades","sharpe","pnl")}
        metrics.update(ticks=sum(m[0]=="tick" for m in c.tape),recovered=sum(bool(m[-1]) for m in c.tape),
                       responses=len(c.times),slow=sum(x>=.5 for x in c.times),max_seconds=max(c.times,default=0))
        metrics.update(checked_steps=c.checked,mismatched_steps=c.mismatched)
        trades=a.get("trades")
        if isinstance(trades,list) and trades and all(isinstance(t,dict) and isinstance(t.get("pnl"),(int,float)) for t in trades):
            metrics.update(record_count=len(trades),record_wins=sum(t["pnl"]>0 for t in trades))
        summary = dict(server=metrics)
        try:
            summary["paper"]=compare_tape(rows,news,c.tape)
        except Exception as exc:
            summary["error"]=type(exc).__name__
        try:
            m=c.market()
            print("Final qualifier fields", sorted(m.get("qualifier") or {}))
            for k,v in (m.get("qualifier") or {}).items():
                if k in ("sharpe","return_pct","completed_trades","max_dd_pct") and isinstance(v,(float,int)):
                    metrics[k]=v
        except Exception:
            pass
        print(json.dumps(summary,indent=2))
        path = ROOT / "research"
        path.mkdir(exist_ok=True)
        (path / "session_metrics.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    url="https://qualifier.muniquant.org"
    key=getpass("Key: ")
    with Client(url,key) as c:
        a,m=c.account(),c.market()
        b=a.get("bot") or {}
        print(b.get("name"),b.get("active"),b.get("position"),m.get("state"),m.get("starts_in"),m.get("qualifier"))
        if b.get("name")!="gemini_bot" or not b.get("active") or m.get("state")=="finished":
            sys.exit("Inactive bot, different bot or session ended")
    if input("Switch? ")=="yes":
        live(url,key)
