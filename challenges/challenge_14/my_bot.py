"""macOS qualifier bot, based on qualifier_bot_template.py. One verified session only."""
from __future__ import annotations

import csv
import fcntl
import getpass
import logging
import math
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from muniquant_client import APIError, Client, ServerUnavailable
from strategy import Strategy, update_variance, MAX_LOTS

USE_EXAMPLES = False
SERVER = 'https://qualifier.muniquant.org'
ROUND = 'round-7-20261230T050908Z'
START_AT = 1798610948.5631032
STEPS = 2040
ROOT = Path(__file__).resolve().parent
log = logging.getLogger('qualifier')


def calendar():
    date = datetime(2026, 12, 29)
    result = []
    while len(result) < STEPS:
        if date.weekday() < 5:
            for hour in range(8, 20):
                result.append((f'{date:%Y-%m-%d} {hour:02d}:00', ('Mon','Tue','Wed','Thu','Fri')[date.weekday()]))
        date += timedelta(days=1)
    return result


CLOCK = calendar()


def history():
    var, close = 1., None
    with (ROOT / 'prices_hourly.csv').open() as stream:
        for row in csv.DictReader(stream):
            close = float(row['close'])
            var = update_variance(var, int(row['timestamp'][11:13]), float(row['open']), close)
    with (ROOT / 'news.csv').open() as stream:
        pending = [n for n in csv.DictReader(stream) if n['tradable_from_bar'] == CLOCK[0][0]]
    return var, close, pending


def verify(c):
    m = c.market()
    if (m.get('profile') != 'qualifier-2026-12' or m.get('total_steps') != STEPS
            or m.get('seconds_per_step') != .5 or m.get('state') not in ('ready', 'running')
            or (m.get('state') == 'ready' and m.get('start_at') != START_AT)):
        raise SystemExit('Session is over or does not match. No orders sent.')
    for name in ('prices_daily.csv', 'prices_hourly.csv', 'news.csv'):
        response = c.http.get('/data/history/' + name, headers={'X-API-Key': c.api_key}, timeout=30.)
        if response.status_code != 200 or response.content != (ROOT / name).read_bytes():
            raise SystemExit(f'Cannot confirm session against {name}. No orders sent.')
    log.info('Active session matches all three historical files.')


def position(account):
    bot = account.get('bot') or {}
    if not bot.get('active') or not isinstance(bot.get('position'), int):
        raise SystemExit('An active bot key is required.')
    if abs(bot['position']) > MAX_LOTS:
        raise SystemExit('Unexpected bot position. Check My bots.')
    return bot['position']


class Signals:
    def __init__(self):
        self.var, self.close, self.pending = history()
        self.rule = Strategy()
        self.step = -1

    def snapshot(self, msg):
        step = msg.get('step')
        if not isinstance(step, int) or not -1 <= step < STEPS:
            return
        # On a mid-session restart approximate volatility from available closes.
        if step > self.step:
            prices = msg.get('history') or []
            for j, price in enumerate(prices[::-1][:step+1][::-1], start=max(0,step+1-len(prices))):
                if j > self.step and isinstance(price, (float,int)) and price > 0:
                    if j == self.step + 1:
                        self.var = update_variance(self.var, 8+j%12, self.close, price)
                    self.step, self.close = j, price
            self.step, self.close = step, msg.get('mid') or self.close
        first = max(0, (step+1)//12 * 12)
        if first < STEPS:
            bar, weekday = CLOCK[first]
            batch = (self.pending if first == 0 else []) + (msg.get('news') or [])
            # Only use the known prior close batch or news from a complete ready snapshot
            # to infer a missing headline on restart.
            self.rule.target(bar, weekday, batch, self.var, self.close, 0,
                             complete=(first == 0 or step == first-1 and 'news' in msg))

    def tick(self, msg, held):
        step, mid = msg.get('step'), msg.get('mid')
        if not isinstance(step, int) or not self.step < step < STEPS:
            return None
        if not isinstance(mid, (int,float)) or not math.isfinite(mid) or mid <= 0:
            return None
        if step == self.step + 1:
            self.var = update_variance(self.var, 8 + step%12, self.close, mid)
        self.step, self.close = step, mid
        if step + 1 == STEPS:
            return None  # automatic final liquidation
        bar, weekday = CLOCK[step+1]
        clock = msg.get('qualifier') or {}
        batch = msg.get('news')
        want = self.rule.target(bar, weekday, batch or [], self.var, mid, held,
                                complete=isinstance(batch, list))
        if msg.get('recovered') or (clock.get('next_bar') or '')[:16] != bar:
            return None
        return want


def trade(c, signals):
    c.retries = 3
    held = position(c.account())
    log.info('Verified active bot, current position %+d', held)
    c.retries = 0
    last_http = time.monotonic()
    synced = True
    for msg in c.stream(idle_timeout=8, give_up_after=120):
        kind = msg.get('type')
        if msg.get('round') not in (None, ROUND) or (kind == 'snapshot' and msg.get('round') != ROUND):
            raise SystemExit('Round changed. Stopping.')
        if kind == 'finished' or msg.get('state') == 'finished' or msg.get('finished'):
            break
        if kind == 'snapshot':
            if msg.get('state') == 'ready' and msg.get('start_at') != START_AT:
                raise SystemExit('Start time changed.')
            signals.snapshot(msg)
            synced = False
            log.info('connected, waiting for the session ... state=%s step=%s',msg.get('state'), signals.step)
            if msg.get('state') == 'ready' and START_AT - time.time() > 3:
                continue
        if kind in ('snapshot', 'warmup'):
            try:
                held = position(c.account())
                last_http = time.monotonic()
                synced = True
                log.info('Position verified, ready for current ticks.')
            except ServerUnavailable:
                log.warning('Account read failed, reconciling on next live tick.')
            continue
        if kind == 'hello':
            synced = False
            continue
        if kind != 'tick':
            continue
        want = signals.tick(msg, held)
        if want is None:
            continue
        if signals.step % 120 == 0:
            log.info('Step %d / %d, bot position %+d', signals.step, STEPS, held)
        try:
            if not synced:
                held = position(c.account())
                synced = True
                last_http = time.monotonic()
                continue
            # A stale event updates the model, never the account.
            ts = msg.get('ts')
            if isinstance(ts, (float, int)) and time.time() - ts > .34:
                log.warning('Skipping stale step %d', signals.step)
                continue
            if want != held:
                # The template's multi-request exposure helper is too slow for one-bar signals.
                # Orders settle completely. Reconcile after errors and on periodic account reads.
                delta = want - held
                if abs(want) > MAX_LOTS or abs(delta) > 5:
                    raise SystemExit('Position guard triggered.')
                sent = time.monotonic()
                result = c.order('buy' if delta > 0 else 'sell', abs(delta))
                last_http = time.monotonic()
                filled = result.get('filled')
                if isinstance(filled, int) and not isinstance(filled, bool) and filled == abs(delta):
                    held = want
                else:
                    held = position(c.account())
                log.info('Step %d order %+d, target %+d, position %+d, %.0f ms',
                         signals.step, delta, want, held, (last_http-sent)*1000)
            elif time.monotonic() - last_http > 3.1:
                # Keep TLS warm for a one-bar entry and detect outside position changes.
                held = position(c.account())
                last_http = time.monotonic()
        except APIError as error:
            log.warning('Step %d, %s, will reconcile before trading', signals.step, type(error).__name__)
            synced = False
    c.retries = 3
    a = c.account()
    log.info('Session over, equity %.2f, position %s, completed trades %s',
             a['equity'], a.get('position'), len(a.get('completed_trades') or [])
             if isinstance(a.get('completed_trades'), list) else a.get('completed_trades'))
    return a


class CountdownSocket:
    """Keep consuming the authenticated feed during analysis, warm REST just before play."""
    def __init__(self, socket):
        self.send, self.close = socket.send, socket.close
        self.receive = socket.recv
        self.warmup = START_AT - time.time() > 3

    def recv(self, timeout):
        if self.warmup:
            remaining = START_AT - 3 - time.time()
            if remaining > 0:
                try:
                    return self.receive(timeout=remaining)
                except TimeoutError:
                    pass
            self.warmup = False
            return '{"type":"warmup"}'
        return self.receive(timeout=timeout)


class LiveClient(Client):
    def _websocket(self, path):
        return CountdownSocket(super()._websocket(path))


def run(key):
    with LiveClient(SERVER, key, retries=0, timeout=3.) as c:
        verify(c)
        signals = Signals()
        log.info('Start %s local time.', datetime.fromtimestamp(START_AT))
        return trade(c, signals)


if __name__ == '__main__':
    with (ROOT / '.session.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('This bot is already running.')
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                            handlers=[logging.StreamHandler(), logging.FileHandler(ROOT/'session.log')])
        logging.getLogger('httpx').setLevel(logging.WARNING)
        run(getpass.getpass('Bot key: '))
