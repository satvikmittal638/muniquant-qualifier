"""Read the most recently completed qualifier result at the session's known start time.
Filter by start time or explicit challenge ID. Never display team or unrelated session data."""
from getpass import getpass
import json
import sys
from my_bot import ROOT, Client

LIVE_AT = 1798480594.78563

def matches(item,challenge=None):
    if challenge is not None:
        return str(item.get("id"))==challenge
    return (abs((item.get("live_at") or 0)-LIVE_AT)<3 or
            abs((item.get("started_at") or 0)+3600-LIVE_AT)<3)

def main():
    challenge=sys.argv[1] if len(sys.argv)==2 else None
    with Client("https://qualifier.muniquant.org",getpass("Key: ")) as c:
        team=c.request("GET","/team")
        items=team["challenges"]
        if isinstance(items,dict):
            items=[dict(v,id=k) for k,v in items.items()]
        selected=[q for q in items if matches(q,challenge)]
        if len(selected)!=1:
            print("No exact match. Available field names",sorted(items[0]))
            return
        q=selected[0]
        result=q.get("result") or {}
        print("Session",q.get("id"),q.get("state"),"fields",sorted(result))
        metrics={k:v for k,v in result.items() if isinstance(v,(int,float)) and k in
                 ("return_pct","sharpe","equity","trades","min_trades","fills","max_dd_pct","wins","win_rate")}
        print(metrics)
        if metrics:
            (ROOT/"research/official.json").write_text(json.dumps(metrics,indent=2)+"\n")
        a=c.request("GET","/account",params={"challenge":q["id"]})
        print("Final position",a.get("position"),"completed trades",a.get("completed_trades"))
        for key in ("history","trades"):
            v=a.get(key)
            if isinstance(v,list) and v and isinstance(v[0],dict):
                print(key,len(v),sorted(v[0]))
                for fld in ("pnl","realized_pnl","net_pnl"):
                    if all(isinstance(t.get(fld),(float,int)) for t in v):
                        print(key,fld,"wins",sum(t[fld]>0 for t in v),"total",sum(t[fld] for t in v))

if __name__=='__main__':
    main()
