"""Challenge 6, second revision. Uses the original bot's daily rule and client.
Use run_session_v2.py to launch one guarded session on this Mac.
"""
from __future__ import annotations

import csv
import math
import queue
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

from my_bot import Strategy as Policy, number
from muniquant_client import APIError, Unauthorized

USE_EXAMPLES = False
LOOKBACK = 6
HOLD = 6
VOL_BARS = 60
THRESHOLD = 1.0
MAX_LONG, MAX_SHORT = 2, 3


def history_seed():
    """Only the 61 latest completed closes in this challenge."""
    with Path(__file__).with_name('prices_hourly.csv').open(newline='') as f:
        return list(deque((float(b['close']) for b in csv.DictReader(f)), maxlen=VOL_BARS+1))


def stamp(value):
    return str(value or '')[:16].replace('T', ' ')


def following(bar):
    t = datetime.fromisoformat(bar)
    if t.hour != 19:
        t += timedelta(hours=1)
    else:
        t = t.replace(hour=8) + timedelta(days=3 if t.weekday()==4 else 1)
    return t.strftime('%Y-%m-%d %H:00')


def is_macro(n, bar, nxt):
    if not isinstance(n, dict) or (n.get('category'), n.get('window'), n.get('sentiment')) != (
            'MACRO', 'intraday', 'positive'):
        return False
    when = stamp(n.get('tradable_from_bar'))
    if when:
        return when == nxt
    return stamp(n.get('timestamp'))[:13] == bar[:13]


class Strategy(Policy):
    def __init__(self, closes):
        super().__init__()
        self.prices = deque(closes, maxlen=VOL_BARS+1)
        self.sigma = self.volatility()
        self.macro_lots = 0
        self.bars_left = 0
        self.expected_bar = ''
        self.daily_lots = 0

    def volatility(self):
        p = list(self.prices)
        if len(p)<2:
            return .004  # only for replay at the very start of the CSV
        return math.sqrt(sum(math.log(b/a)**2 for a,b in zip(p,p[1:]))/(len(p)-1))

    def update(self, msg):
        if msg.get('type') != 'tick':
            return super().update(msg)
        step = msg.get('step')
        if not isinstance(step,int) or step<=self.last_step:
            return None
        clock = msg.get('qualifier') or {}
        bar, nxt = stamp(clock.get('bar')), stamp(clock.get('next_bar'))
        recovered = bool(msg.get('recovered'))
        contiguous = step == self.last_step+1
        if recovered and contiguous and not bar and self.expected_bar:
            # Rebuild the local calendar only for updating state. Never execute a replay.
            bar = self.expected_bar
            nxt = following(bar)
        mid = number(msg.get('mid'))
        if not contiguous or not mid or mid<=0 or (self.expected_bar and self.expected_bar!=bar):
            self.prices.clear()
            self.macro_lots = self.bars_left = 0
        self.expected_bar = nxt
        if mid and mid>0:
            self.prices.append(mid)
        daily = super().update(dict(msg, recovered=False, qualifier={'bar':bar,'next_bar':nxt}))
        if not bar:
            self.bars_left = 0
            return None
        if bar[11:16]=='19:00':
            self.sigma = self.volatility()
            self.bars_left = 0
        if daily is None:
            return None
        self.daily_lots = daily
        overnight = bar[:10] != nxt[:10]
        if overnight:
            self.bars_left = 0
        elif len(self.prices)>=LOOKBACK+1 and any(is_macro(n,bar,nxt) for n in msg.get('news') or []):
            move = self.prices[-1]/self.prices[-1-LOOKBACK]-1
            if move and abs(move)>=THRESHOLD*self.sigma*math.sqrt(LOOKBACK):
                self.macro_lots = 1 if move>0 else -1
                self.bars_left = HOLD
        extra = self.macro_lots if self.bars_left>0 else 0
        self.bars_left = max(0,self.bars_left-1)
        if daily*extra<0:
            extra=0
        if recovered:
            return None
        return max(-MAX_SHORT,min(MAX_LONG,daily+extra))


def batches(client):
    """Drain every tick while REST is busy, executing only the latest market decision."""
    inbox = queue.SimpleQueue()
    def receive():
        try:
            for msg in client.stream():
                if msg.get("type") not in ("tick","snapshot","hello","finished"):
                    continue
                inbox.put(msg)
                if msg.get('type')=='finished':
                    return
        except Exception as exc:
            inbox.put(exc)
        finally:
            inbox.put(None)
    threading.Thread(target=receive,daemon=True,name='qualifier-feed').start()
    while True:
        msg = inbox.get()
        if msg is None:
            return
        if isinstance(msg,Exception):
            raise msg
        yield msg, inbox.empty


def trade(client, seed, log=print, buffered=True, clock=time.monotonic):
    state = Strategy(seed)
    position = None
    actions = deque()
    feed = batches(client) if buffered else ((m,lambda:True) for m in client.stream())
    for msg,is_current in feed:
        kind=msg.get('type')
        if kind=='finished' or (kind in ('hello','snapshot') and msg.get('state')=='finished'):
            log('session over')
            return
        if kind in ('hello','snapshot'):
            position=None
        want=state.update(msg)
        if want is None:
            continue
        bar=stamp((msg.get('qualifier') or {}).get('bar'))
        if not is_current():
            continue
        try:
            if position is None or (bar.endswith('18:00') and want==position):
                position=client.position()
            if want==position or not is_current():
                continue
            delta=want-position
            if abs(delta)>5:
                raise RuntimeError('Position outside strategy limits')
            now=clock()
            while actions and actions[0]<=now-1:
                actions.popleft()
            if len(actions)>=5:
                log(f'{bar} rate guard, reconcile next tick')
                position=None
                continue
            actions.append(now)
            side='buy' if delta>0 else 'sell'
            client.order(side,abs(delta))
            elapsed=round((clock()-now)*1000)
            position=client.position()
            log(f'{bar} {side} {abs(delta)}, policy {state.daily_lots:+d}, target {want:+d}, actual {position:+d}, order RTT {elapsed} ms')
            if position!=want:
                position=None
        except Unauthorized:
            raise
        except APIError as exc:
            position=None
            log(f'{bar} {type(exc).__name__}, reconciling before any retry')
