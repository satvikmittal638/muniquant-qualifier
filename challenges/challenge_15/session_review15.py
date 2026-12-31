"""Read-only local audit of confirmed fills and account checkpoints. No API calls."""
from pathlib import Path
import re
from statistics import median
import math

root = Path(__file__).resolve().parent

def audit():
    log = (root/'session15.log').read_text().split('First live tick')[-1]
    orders = re.findall(r'\b(\d+) \d{4}-\d+-\d+ \d+:\d+ order=([+-]\d+) target=([+-]\d+) filled (\S+) (\d+)ms',log)
    latencies = []
    known, peak, volume, complete, partial = 0,0,0,0,0
    by_step = {}
    for step,qty,target,fill,lat in orders:
        latencies.append(int(lat))
        qty = int(qty)
        try:
            fill = int(float(fill))
        except ValueError:
            partial+=1
            continue
        partial+=fill!=abs(qty)
        known+=fill if qty>0 else -fill
        peak=max(peak,abs(known))
        by_step[int(step)]=(known,int(target))
        volume+=fill
    print('Logged orders',len(orders),'filled lots',volume,'partial/unknown',partial,
          'peak observed bot lots',peak,'last bot lots before automatic liquidation',known)
    if latencies:
        print('Response latency median, p95, max ms',median(latencies),sorted(latencies)[math.ceil(.95*len(latencies))-1],max(latencies))
    print('Off-target steps after last logged order',sum(q!=t for q,t in by_step.values()),
          'multiple orders on a tick',len(orders)-len(by_step))
    print({tag:log.count(tag) for tag in ('API issue','Rate limited','Order rate limit','Recovered bar',
        'Skipping stale order','Resynchronizing','Checkpoint unavailable','Incomplete opening history')})
    checkpoints=re.findall(r'Bars (\d+) equity (\S+) position (\S+) completed (\S+)',log)
    if checkpoints:
        print('Latest account sample',checkpoints[-1])
    for line in log.splitlines():
        if any(tag in line for tag in ('End of session','Session over','Status','Final metrics')):
            print(line)

if __name__=='__main__':
    audit()
