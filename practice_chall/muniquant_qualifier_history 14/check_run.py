"""Inspect the matching bot's local log. No network access or credentials."""
from pathlib import Path
import re,statistics
from datetime import datetime
from my_bot import ROOT

def inspect():
    lines=(ROOT/'session.log').read_text().splitlines()
    positions=[]
    delays=[]
    directions=[]
    steps=[]
    issues=[]
    checked=0
    for line in lines:
        z=re.search(r'Step (\d+) order ([-+]\d+), target ([-+]\d+), position ([-+]\d+), (\d+) ms',line)
        if z:
            step,delta,goal,held,delay=map(int,z.groups())
            prev=positions[-1] if positions else 0
            if abs(held)>5 or abs(delta)>5 or held!=goal or held!=prev+delta or (steps and step<=steps[-1]):
                issues.append(('reconcile',step))
            if held and prev*held<=0:
                directions.append(1 if held>0 else -1)
            positions.append(held)
            delays.append(delay)
            steps.append(step)
        elif any(t in line for t in ('Skipping','reconcil','reconnect','failed','unavailable','Error','warning','lost')):
            issues.append(line)
        m=re.search(r'Step (\d+) / ',line)
        if m:
            checked=int(m.group(1))
    print('last step logged',max(steps[-1] if steps else 0,checked),'orders',len(steps),'entries',len(directions),
          'last position',positions[-1] if positions else 0,'max lots',max(map(abs,positions),default=0))
    if delays:
        print('latency median p95 max ms',statistics.median(delays),sorted(delays)[int(.95*(len(delays)-1))],
              max(delays),'over 400 ms',sum(d>400 for d in delays))
    print('issues',len(issues),issues[-2:])
    if 'Session over' in lines[-1]:
        print(lines[-1])

if __name__=='__main__':
    inspect()
