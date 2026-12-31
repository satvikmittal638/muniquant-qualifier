"""Closed-bar signals. Target i is set at open i from information through i-1."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import DAYS, load
from ..research import opening, schedule
from .audit import features


@dataclass
class Inputs:
    b: pd.DataFrame
    n: pd.DataFrame
    day: pd.DataFrame
    w: pd.DataFrame
    inv: np.ndarray
    mh: np.ndarray
    vol: np.ndarray
    start: int
    price: np.ndarray


def inputs():
    b, n, _, a = load(DAYS)
    d, _ = features(b, n, a)
    w, _ = opening(n, a.index)
    ix = w.INVE - 400
    inv = schedule(np.sign(ix) * (ix.abs() >= 1000))
    mh = np.sign(d.score).values * d.good.values
    vol = np.sqrt(
        pd.Series((10000 * np.log(b.close / b.open)) ** 2).rolling(60).mean().shift().values[::12]
    )
    return Inputs(b, n, d, w, inv, mh, vol, b.index.searchsorted("2025-01-01"), b.open.to_numpy())


def pulse(x, look=60, cut=0.05, log=False):
    ret = np.zeros(len(x.price))
    r = x.price[look:] / x.price[:-look]
    ret[look:] = np.log(r) if log else r - 1
    return np.where(abs(ret) > cut + 1e-12, -np.sign(ret), 0).astype(int)


def fade(sig, start, end, hold=60, restart=0):
    # Fixed expiration, never renew early. Block repeats for one bar if restart=1.
    target = np.zeros(end - start, dtype=int)
    candidates = np.flatnonzero(sig[start + 1 : end]) + start + 1
    available = start + 1
    for i in candidates:
        if i >= available:
            target[i - start : i - start + hold] = sig[i]
            available = i + hold + restart
    return target


def bb(x, start, end, look=200):
    p = pd.Series(x.price)
    z = ((p - p.rolling(look).mean()) / p.rolling(look).std(ddof=0)).values
    q = np.zeros(end - start, dtype=int)
    pos = 0
    close = start
    for i in range(start + 1, end):
        if pos and (pos * z[i] >= 0 or i >= close):
            pos = 0
        elif not pos and abs(z[i]) >= 2:
            pos = -np.sign(z[i])
            close = i + 60
        q[i - start] = pos
    return q


def paths(x, start, end, full=False):
    sig = pulse(x)
    mom = fade(sig, start, end)

    def slot(v):
        out = v[start:end].copy()
        out[0] = 0
        return out

    inv = slot(x.inv)
    mh = slot(schedule(x.mh, 12))
    liq = slot(schedule(x.mh * x.day.liquid, 12))
    strict = slot(schedule(x.mh * (x.day.score.abs() == 2), 12))
    p = {
        "hold": slot(np.ones_like(x.inv)),
        "mh": mh,
        "liquid": liq,
        "strict": strict,
        "mom": mom,
        "blend": mom + mh,
        "blend_liq": mom + liq,
        "inventory": inv,
        "inventory_mom": 2 * inv + mom,
    }
    if full:
        p.update(
            bb100=bb(x, start, end, 100),
            bb200=bb(x, start, end, 200),
            mom_log=fade(pulse(x, log=True), start, end),
            mom_pause=fade(sig, start, end, restart=1),
        )
        ret = (x.b.close / x.b.open - 1).values.reshape(-1, 12)
        for s, t in [(15, 16), (8, 10), (10, 19)]:
            z = np.zeros_like(ret, dtype=int)
            z[:, t - 8] = np.sign(ret[:, s - 8]) * (abs(ret[:, s - 8]) > 0.006)
            p[f"h{s}_{t}"] = slot(z.ravel())
    return p


def fast(x, start, q, fee=2.5, delay=0):
    q = np.asarray(q, dtype=int)
    if delay:
        q = np.concatenate([np.zeros(delay, dtype=int), q[:-delay]])
    o = x.price[start : start + len(q)]
    c = x.b.close.values[start : start + len(q)]
    dq = np.diff(q, prepend=0)
    fees = 25 * abs(dq) * o * (fee / 10000)
    pnl = 25 * (c - o) * q - fees
    equity = 1e6 + np.r_[0, pnl.cumsum()]
    assert np.max(abs(q)) <= 20 and np.max(abs(dq)) <= 5
    assert np.all((abs(q) * 25 * o * (1 + fee / 10000) <= equity[:-1]) | (dq == 0))
    done = (q != 0) & (q * np.r_[q[1:], 0] <= 0)
    return pnl / equity[:-1], done, pnl, fees


def metrics(r, done, pnl, fees):
    sd = r.std(ddof=1)
    return dict(
        sharpe=np.sqrt(3024) * r.mean() / sd if sd else 0,
        trades=int(done.sum()),
        net=pnl.sum(),
        fees=fees.sum(),
        return_pct=pnl.sum() / 1e4,
    )


def dynamic(x, start, q, scale=1.0, pace=True):
    # Rebalance on a change in the desired fraction. Allow up to five clips per second.
    cash = 0.0
    pos = 0
    eq = 1e6
    r = []
    pnl = []
    held = []
    fees = []
    actions = 0
    blocked = 0
    desired = 0
    for i, s in enumerate(q):
        o = x.price[start + i]
        c = x.b.close.iat[start + i]
        cap = min(20, int(eq // (25 * o * 1.00025)))
        if i == 0 or s != q[i - 1]:
            desired = int(np.sign(s)) * min(20, int(abs(s) * scale * eq // (25 * o * 1.00025)))
        adj = int(np.clip(desired, -cap, cap)) if desired != pos else pos
        d = adj - pos
        lim = 5 - actions if pace else 8
        if abs(d) > lim * 5:
            blocked += 1
            d = int(np.sign(d)) * lim * 5
        actions = (abs(d) + 4) // 5
        pos += d
        fees.append(abs(d) * 25 * o * 0.00025)
        change = 25 * pos * (c - o) - fees[-1]
        cash += change
        pnl.append(change)
        held.append(pos)
        r.append(change / eq)
        eq = 1e6 + cash
    held = np.array(held)
    return (
        np.array(r),
        (held != 0) & (held * np.r_[held[1:], 0] <= 0),
        np.array(pnl),
        np.array(fees),
    ), blocked
