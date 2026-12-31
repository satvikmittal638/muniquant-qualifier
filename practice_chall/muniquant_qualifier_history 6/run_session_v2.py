"""Single-session launcher for Challenge 6. On macOS use python run_session_v2.py.
The optional --wait-for PID starts disarmed until the previous worker exits.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import signal
import shutil
import subprocess
import sys
import time
from getpass import getpass
from pathlib import Path

import httpx
from run_session import Session, PositionChanged, URL, ROOT, note
from my_bot_v2 import history_seed, trade

LOG = ROOT / 'session_v2.log'


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


class GuardedSession(Session):
    armed = False
    prior = None
    start_time = 0.0

    def stream(self):
        for msg in super().stream():
            if not self.armed:
                if msg.get('type') != 'snapshot':
                    continue
                if msg.get('state') != 'ready':
                    raise RuntimeError('Expected the waiting-room snapshot')
                if alive(self.prior):
                    note('STANDBY. Verified feed, orders blocked until prior worker exits.')
                    while alive(self.prior):
                        if time.time() >= self.start_time-90:
                            raise RuntimeError('Prior worker remains active. Standby canceled.')
                        time.sleep(.25)
                m=self.market()
                if m.get('state')!='ready' or m.get('start_at')!=self.start_time:
                    raise RuntimeError('Session changed during handover')
                if self.position()!=0 or self.account().get('position')!=0:
                    raise RuntimeError('Account changed during handover')
                self.armed=True
                note('ARMED. One active Challenge 6 worker, account flat, waiting for first tick.')
            if msg.get('type')=='tick' and isinstance(msg.get('step'),int) and msg['step']%120==119:
                note(f"Reached step {msg['step']+1} of 2040")
            yield msg

    def order(self,side,qty):
        if not self.armed or qty<1 or qty>5:
            raise RuntimeError('Order guard prevented an unarmed or invalid order')
        return super().order(side,qty)


def worker(prior):
    key=sys.stdin.readline().strip()
    sys.stdin.close()
    if not key:
        raise RuntimeError('Missing key')
    # Lock held until process exit, even during reconnects.
    fcntl.flock(sys.stdout.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
    note(f'Process {os.getpid()} starting disarmed')
    seed=history_seed()
    with httpx.Client(base_url=URL,timeout=5,limits=httpx.Limits(keepalive_expiry=20)) as http:
        with GuardedSession(URL,key,http=http,retries=0,backoff=.12) as c:
            c.prior=prior
            c.start_time=c.verify()
            if shutil.which('caffeinate'):
                subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())],stdin=subprocess.DEVNULL)
            signal.alarm(max(1,int(c.start_time-time.time())+1800))
            trade(c,seed,log=note)
            c.armed=False
            a=c.account()
            note(f"Final equity {a.get('equity')}, completed trades {a.get('completed_trades')}, position {a.get('position')}")


def launch(prior):
    key=getpass('Qualifier key (hidden): ').strip()
    if not key:
        raise SystemExit('No key entered')
    # Use the same log inode for both the lock and the child output.
    with LOG.open('a') as log:
        os.fchmod(log.fileno(),0o600)
        try:
            fcntl.flock(log.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A V2 worker already holds this session lock.')
        args=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker']
        if prior:
            args.extend(['--wait-for',str(prior)])
        child=subprocess.Popen(args,cwd=ROOT,stdin=subprocess.PIPE,stdout=log,stderr=log,
                               start_new_session=True,text=True)
        child.stdin.write(key+'\n')
        child.stdin.close()
    print(f'Process {child.pid}. Confirm ARMED in {LOG.name} before relying on it.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--wait-for',type=int)
    args=parser.parse_args()
    if args.wait_for is not None and args.wait_for<=1:
        parser.error('Need an existing worker PID')
    if args.worker:
        try:
            worker(args.wait_for)
        except (RuntimeError,PositionChanged) as exc:
            note(f'Stopped. {exc}')
            sys.exit(1)
        except Exception as exc:
            note(f'Stopped. {type(exc).__name__}')
            sys.exit(1)
    else:
        launch(args.wait_for)
