"""Read-only Challenge 13 session checkpoint. Keep only prices, bot fills and relevant news fields."""
import csv
import json
import os
from getpass import getpass
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from my_bot import Client,SERVER,ROUND

def checkpoint(client):
    dest=OUT/'session13.json'
    cached=json.loads(dest.read_text()) if dest.exists() else dict(round=ROUND,seq=-1,ticks=[],fills=[])
    assert cached['round']==ROUND
    # A finished team session must be selected explicitly once the server
    # switches the default endpoint to an unplayed challenge.
    client.http.headers.update({'X-Challenge':'2026-12-28'})
    feed=client.ticks(cached['seq'],ROUND)
    if feed['round']!=ROUND or feed['reset']:
        raise ValueError('Challenge 13 prices unavailable at requested sequence')
    new=feed['ticks']
    ticks=cached['ticks']
    for t in new:
        if ticks and t['step']<=ticks[-1]['step']:continue
        ticks.append({k:t.get(k) for k in ('step','seq','mid','ts')})
    cached['seq']=feed['seq']
    if ticks:
        print('observations',len(ticks),'steps',ticks[0]['step'],ticks[-1]['step'])
    account=client.account()
    detail={k:account.get(k) for k in ('position','equity','pnl','completed_trades')}
    cached['account']=detail
    print('account',detail)
    if account.get('history'):
        item=account['history'][0]
        print('fill fields',list(item))
        keys=('step','seq','side','qty','lots','price','ts','filled','mid','day','bar','reason','quantity')
        records=[{k:h.get(k) for k in keys if k in h} for h in account['history']]
        print('last fill',records[0])
        for rec in records:
            if rec not in cached['fills']:cached['fills'].append(rec)
    cached['news']=[{k:h.get(k) for k in ('category','window','sentiment','strength','tradable_from_bar')}
                    for h in client.news()]
    print('headlines',len(cached['news']))
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(cached,separators=(',',':')))
    os.replace(tmp,dest)

if __name__=='__main__':
    os.umask(0o077)
    with Client(SERVER,getpass(),retries=1) as client:
        checkpoint(client)
