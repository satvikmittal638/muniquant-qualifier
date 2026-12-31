"""Read only. Follow an already running Challenge 11 bot until completion."""
from pathlib import Path
import getpass
import time
import datetime
import re
import my_bot

def stamp():
    return datetime.datetime.now().strftime('%H:%M:%S')

def show_stats(account):
    for key in ('equity','position','sharpe','sharpe_ratio','completed_trades','return_pct','pnl','max_dd_pct','drawdown_pct','eligible','wins'):
        v=account.get(key)
        if isinstance(v,(int,float,bool)):
            print(key,v,end=' ')
    print()

def monitor(c):
    last=-1
    last_adv=time.monotonic()
    old=0
    prevpos=0
    log=my_bot.HERE/'live.log'
    end=time.monotonic()+1800
    finished=None
    poll=0
    while time.monotonic()<end:
        lines=log.read_text().splitlines()
        for line in lines[old:]:
            action=re.search(r'(buy|sell) (\d+) -> (-?\d+) lots \(target (-?\d+)\)',line)
            if action:
                side,q,pos,target=action.groups()
                new=prevpos+(1 if side=='buy' else -1)*int(q)
                if new!=int(pos) or pos!=target or not (-5<=new<=0 and 1<=int(q)<=5):
                    print(stamp(),'CHECK fill',line)
                prevpos=int(pos)
            elif line.startswith('Session over'):
                finished=time.monotonic()
                print(stamp(),line)
            elif not line.startswith(('Tick ','connected,')):
                print(stamp(),'CHECK log',line[:140])
        old=len(lines)
        if time.monotonic()>=poll or finished is not None:
            try:
                m=c.market()
                a=c.account()
                bot=a.get('bot') or {}
                step=m.get('step',-1)
                state=m.get('state')
                if step>last:
                    last_adv=time.monotonic()
                last=step
                print(stamp(),'state',state,'step',step,'of',m.get('total_steps'),'bot',bot.get('position'),'active',bot.get('active'),'team',end=' ')
                show_stats(a)
                if state=='finished' or m.get('finished') or finished is not None:
                    print('Final account numeric data above, bot below')
                    show_stats(bot)
                    print('Result fields',[k for k in a if 'sharpe' in k or 'result' in k or 'score' in k])
                    return
                if state!='running' or not bot.get('active') or time.monotonic()-last_adv>40:
                    print(stamp(),'CHECK market or bot state')
                if prevpos!=bot.get('position') and len(log.read_text().splitlines())==old:
                    print(stamp(),'CHECK position against log',prevpos)
                poll=time.monotonic()+24
            except Exception as exc:
                print(stamp(),'CHECK read failed',type(exc).__name__,getattr(exc,'status',None))
                if finished is not None:
                    return
                poll=time.monotonic()+12
        time.sleep(2)

if __name__=='__main__':
    with my_bot.Client(my_bot.SERVER,getpass.getpass('Challenge 11 bot key: ').strip(),timeout=5,retries=1) as client:
        monitor(client)
