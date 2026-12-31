"""muniQuant qualifier bot (kit). Usage:
    python -P bot.py <server url> <bot key> <history folder> [--dry] [--tag NAME]
    python -P bot.py replay <history folder> [days]          (offline: replays the last days of the history through the live code)
Decision at each tick (bar t closed) for bar t+1. Orders go out on a worker thread; the latest target wins."""
from __future__ import annotations
import sys, json, time, threading, math
from collections import deque
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import importlib, os
import features as FT
ST = importlib.import_module(os.environ.get("MQ_STRATEGY", "strategy"))   # strategy (hand-set) or strategy_cfg (from research.py)

TAIL_DAYS = 225
FAST = os.environ.get("MQ_FAST", "1") == "1"     # incremental features when the strategy only needs day/bar/headline rules
CHECK = os.environ.get("MQ_CHECK", "0") == "1"   # replay only: assert fast path == DataFrame path on every bar                      # bars kept for feature building
LOT_T = 25
WARM_EVERY = float(os.environ.get("MQ_WARM", "2.0"))   # s between account reads: keeps the TLS connection warm for orders


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Executor(threading.Thread):
    """Moves the bot's position to the latest target with direct market orders (max 5 lots each, <= 4 orders/s)."""

    def __init__(self, client, dry=False, sink=None):
        super().__init__(daemon=True)
        self.c, self.dry, self.sink = client, dry, sink
        self.pos = 0; self.target = None; self.ev = threading.Event(); self.stop = False
        self.stamps = deque(); self.acct = {}; self.blocked_target = None; self.fills = 0

    def set_target(self, lots: int):
        if lots != self.target:
            self.blocked_target = None
        self.target = int(lots); self.ev.set()

    def sync(self):
        if self.dry:
            return
        a = self.c.account()
        self.acct = a
        self.pos = int((a.get("bot") or {}).get("position", a.get("position", 0)))

    def _throttle(self):
        while True:
            now = time.monotonic()
            while self.stamps and now - self.stamps[0] > 1.05:
                self.stamps.popleft()
            if len(self.stamps) < 4:
                self.stamps.append(now); return
            time.sleep(0.02)

    def run(self):
        last_sync = time.monotonic()
        while not self.stop:
            self.ev.wait(timeout=0.5); self.ev.clear()
            fails = 0
            while not self.stop and self.target is not None and self.pos != self.target and self.blocked_target != self.target:
                tgt = self.target; d = tgt - self.pos; qty = min(5, abs(d)); side = "buy" if d > 0 else "sell"
                if self.dry:
                    self.pos = tgt; break
                self._throttle()
                try:
                    t0 = time.monotonic()
                    r = self.c.order(side, qty)
                    f = int(r.get("filled", qty)); self.pos += f if side == "buy" else -f; self.fills += 1
                    px = (r.get("fills") or [{}])[0].get("price")
                    if self.sink: self.sink({"ev": "fill", "side": side, "qty": f, "px": px, "pos": self.pos, "ms": round((time.monotonic() - t0) * 1e3)})
                    if f == 0:
                        self.blocked_target = tgt
                except Exception as exc:                       # refused or network: resync, limited retries
                    fails += 1
                    log(f"order {side} {qty} failed: {type(exc).__name__} {getattr(exc, 'detail', exc)}")
                    if self.sink: self.sink({"ev": "order_error", "side": side, "qty": qty, "err": str(getattr(exc, 'detail', exc))[:200]})
                    try: self.sync()
                    except Exception: pass
                    if type(exc).__name__ in ("Rejected", "Unauthorized", "APIError") or fails >= 3:
                        self.blocked_target = tgt
                    time.sleep(0.1)
            if not self.dry and time.monotonic() - last_sync > WARM_EVERY and (self.target is None or self.pos == self.target):
                try:
                    self.sync()
                except Exception as exc:
                    log("account sync failed:", exc)
                last_sync = time.monotonic()


class Book:
    """History + live bars and news; builds the feature row for the next bar."""

    def __init__(self, folder: str, upto: int | None = None):
        h = pd.read_csv(Path(folder) / "prices_hourly.csv", parse_dates=["timestamp"]).sort_values("timestamp")
        n = pd.read_csv(Path(folder) / "news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp")
        self.future = None
        if upto is not None:                                  # replay: keep the rest as the "live" part
            self.future = (h.iloc[upto:].reset_index(drop=True), n[n.tradable_from_bar >= h.timestamp.iloc[upto]].reset_index(drop=True))
            n = n[n.tradable_from_bar < h.timestamp.iloc[upto]]; h = h.iloc[:upto]
        self.ts = list(h.timestamp); self.close = list(h.close.astype(float)); self.first_open = float(h.open.iloc[0])
        cols = ["tradable_from_bar", "category", "sentiment", "window", "strength"]
        cut = h.timestamp.iloc[-1] - pd.Timedelta(days=int(TAIL_DAYS * 1.6))       # older headlines can never be in the tail
        self.news_hist = n.loc[n.tradable_from_bar >= cut, cols].reset_index(drop=True)
        self.news = []                                                              # live headlines (dicts)
        self.n_news_hist = len(n)
        self.cells = {}                                                             # date -> {cell name: strength sum}
        for r in self.news_hist[self.news_hist.tradable_from_bar >= h.timestamp.iloc[-1].normalize()].to_dict("records"):
            self._index(r)
        self.seen = set((str(r.timestamp), r.category, r.sentiment) for r in n.itertuples())
        self.n_hist = len(self.ts)
        last_day = self.ts[-1].normalize()
        days = pd.bdate_range(last_day + pd.offsets.BDay(1), periods=400)
        self.live_ts = [d + pd.Timedelta(hours=8 + k) for d in days for k in range(12)]
        self.last_step = -1
        self._dc = []; self._dc_n = -1

    def _index(self, x):
        d = pd.Timestamp(x["tradable_from_bar"]).normalize()
        k = f"{str(x['category'])[:4]}_{str(x['sentiment'])[:3]}_{str(x['window'])[:3]}"
        c = self.cells.setdefault(d, {}); c[k] = c.get(k, 0.0) + float(x.get("strength") or 0)

    def push_news(self, x):
        self.news.append(x); self._index(x)

    def quick(self, next_ts=None):
        """Fast path (no DataFrame): (row for the next bar, row for the bar that just closed, today's return in bps).
        Covers what day / bar / intraday-headline rules and mean reversion need."""
        nxt = pd.Timestamp(next_ts) if next_ts else self.live_ts[self.last_step + 1]
        t = self.ts[-1]; c = self.close
        if self._dc_n != len(c):                                                    # daily closes, kept incrementally
            if not self._dc:
                self._dc = [c[i] for i in range(11, len(c), 12)] if len(c) % 12 == 0 else [c[i] for i in range(len(c)) if self.ts[i].hour == 19]
            elif t.hour == 19:
                self._dc.append(c[-1])
            self._dc_n = len(c)
        dc = self._dc if nxt.normalize() > t.normalize() else (self._dc[:-1] if t.hour == 19 else self._dc)
        row = {"hour": nxt.hour, "wd": nxt.dayofweek}
        row["d_mom60"] = (dc[-1] / dc[-61] - 1) * 1e4 if len(dc) > 60 else float("nan")
        row["d_sma200"] = (dc[-1] / (sum(dc[-200:]) / 200) - 1) * 1e4 if len(dc) >= 200 else float("nan")
        for k, v in self.cells.get(nxt.normalize(), {}).items(): row["n0_" + k] = v
        cur = {"hour": t.hour, "wd": t.dayofweek, "y": (c[-1] / c[-2] - 1) * 1e4}
        for k, v in self.cells.get(t.normalize(), {}).items(): cur["n0_" + k] = v
        day_ret = sum((c[i] / c[i - 1] - 1) * 1e4 for i in range(len(c) - 12, len(c)))
        return row, cur, day_ret

    def add_news(self, items):
        k = 0
        for x in items or []:
            key = (str(pd.Timestamp(x.get("timestamp"))), x.get("category"), x.get("sentiment"))
            if key in self.seen or not x.get("tradable_from_bar"):
                continue
            self.seen.add(key); k += 1
            self.push_news({"tradable_from_bar": pd.Timestamp(x["tradable_from_bar"]), "category": x.get("category"),
                            "sentiment": x.get("sentiment"), "window": x.get("window"), "strength": float(x.get("strength") or 0)})
        return k

    def add_bar(self, step: int, mid: float, bar: str | None = None) -> bool:
        if step <= self.last_step or mid is None:
            return False
        if step != self.last_step + 1:
            log(f"WARNING gap in bars: have step {self.last_step}, got {step}; filling with last price")
            for s in range(self.last_step + 1, step):
                self.ts.append(self.live_ts[s]); self.close.append(self.close[-1])
        t = self.live_ts[step]
        if bar and pd.Timestamp(bar) != t:
            log(f"WARNING clock mismatch: step {step} expected {t} server says {bar}")
        self.ts.append(t); self.close.append(float(mid)); self.last_step = step
        return True

    def frame(self, next_ts=None) -> pd.DataFrame:
        """Features for the tail incl. one placeholder row for the next bar (last row = decision row)."""
        m = TAIL_DAYS * 12
        ts = self.ts[-m:]; cl = self.close[-m:]
        first_open = self.close[-m - 1] if len(self.close) > m else self.first_open
        nxt = pd.Timestamp(next_ts) if next_ts else self.live_ts[self.last_step + 1]
        ts = ts + [nxt]; cl = cl + [cl[-1]]
        nw = self.news_hist
        if self.news:
            nw = pd.concat([nw, pd.DataFrame(self.news, columns=list(nw.columns))], ignore_index=True)
        return FT.build(pd.DatetimeIndex(ts), np.asarray(cl, float), first_open, nw)


def run_live(url: str, key: str, folder: str, dry: bool, tag: str):
    from muniquant_client import Client
    logdir = HERE / "logs" / tag; logdir.mkdir(parents=True, exist_ok=True)
    fticks = open(logdir / "ticks.jsonl", "a", encoding="utf-8"); fdec = open(logdir / "decisions.jsonl", "a", encoding="utf-8")
    lk = threading.Lock()

    def sink(d):
        with lk:
            fdec.write(json.dumps({"t": round(time.time(), 3), **d}, default=str) + "\n"); fdec.flush()

    book = Book(folder); strat = ST.Strategy(); strat.warm(book)
    log(f"history: {book.n_hist} bars to {book.ts[-1]}, {book.n_news_hist} headlines; strategy {ST.NAME}; dry={dry}")
    with Client(url, key, timeout=4.0, retries=2, backoff=0.2) as c, Client(url, key, timeout=4.0, retries=2, backoff=0.2) as c2:
        ex = Executor(c2, dry=dry, sink=sink)
        try:
            ex.sync(); log(f"account ok: equity {ex.acct.get('equity')}, bot position {ex.pos}, completed {ex.acct.get('completed_trades')}")
        except Exception as exc:
            log("account check failed:", exc)
        ex.start()
        total = 2040; n_ticks = 0
        log("connected, waiting for the session ...")
        for msg in c.stream():
            kind = msg.get("type")
            if kind in ("snapshot", "tick", "finished", "hello", "status"):
                slim = {k: v for k, v in msg.items() if k != "depth"}
                fticks.write(json.dumps({"t": round(time.time(), 3), **slim}, default=str) + "\n"); fticks.flush()
            if kind == "finished":
                break
            if kind == "snapshot":
                total = msg.get("total_steps") or total
                k = book.add_news(msg.get("news"))
                log(f"snapshot: state {msg.get('state')} step {msg.get('step')} (+{k} headlines) starts_in {((msg.get('qualifier') or {}).get('starts_in'))}")
                if (msg.get("step") if msg.get("step") is not None else -1) >= 0 and book.last_step < msg["step"]:
                    try:                                      # started late: fetch what we missed
                        g = c.ticks(-1, msg.get("round"))
                        for t in g.get("ticks", []):
                            book.add_news(t.get("news")); book.add_bar(t.get("step"), t.get("mid"))
                        log(f"backfilled to step {book.last_step}")
                    except Exception as exc:
                        log("backfill failed:", exc)
                continue
            if kind != "tick":
                continue
            t0 = time.monotonic()
            step, mid = msg.get("step"), msg.get("mid")
            clock = msg.get("qualifier") or {}
            book.add_news(msg.get("news"))
            if not book.add_bar(step, mid, clock.get("bar")):
                continue
            if msg.get("recovered") or not clock:
                continue
            n_ticks += 1
            X = book.quick(clock.get("next_bar")) if FAST and getattr(strat, "fast_ok", False) else book.frame(clock.get("next_bar"))
            server_done = ex.acct.get("completed_trades")
            lots, info = strat.decide(X, step=step, total=total, pos=ex.pos, server_completed=server_done)
            ex.set_target(lots)
            ms = round((time.monotonic() - t0) * 1e3)
            sink({"ev": "decide", "step": step, "bar": clock.get("bar"), "mid": mid, "target": lots, "pos": ex.pos, "ms": ms, **info})
            if lots != ex.pos or step % 120 == 0:
                log(f"{clock.get('bar')} step {step} mid {mid} -> target {lots:+d} (pos {ex.pos:+d}) {info.get('why', '')} [{ms} ms] eq {ex.acct.get('equity')} done {server_done}")
        time.sleep(1.0); ex.stop = True
        try:
            t = c.request("GET", "/team"); sink({"ev": "team", "team": t.get("challenges")})   # after the end the key routes to the next challenge, so read results here
            for ch in t.get("challenges", []):
                if ch.get("result"): log("session over, result", ch.get("id"), ch.get("result"))
        except Exception as exc:
            log("final account read failed:", exc)


def run_replay(folder: str, days: int = 170, verbose=True):
    """Offline: last `days` of the history become the live session; same Book/Strategy code as live."""
    h = pd.read_csv(Path(folder) / "prices_hourly.csv")
    upto = len(h) - days * 12
    book = Book(folder, upto=upto); strat = ST.Strategy(); strat.warm(book)
    fh, fn = book.future
    fn["k"] = fn.tradable_from_bar.map(pd.Series(np.arange(len(fh)), index=fh.timestamp))
    by = {k: g.to_dict("records") for k, g in fn.groupby("k")}
    pos = 0; eq = 1_000_000.0; E = [eq]; prev = float(fh.open.iloc[0]); completed = 0; held = 0; t0 = time.time(); tr = 0
    pending = by.get(0, [])
    for x in pending: book.push_news({k: x[k] for k in ("tradable_from_bar", "category", "sentiment", "window", "strength")})
    for k in range(len(fh)):
        px = float(fh.close.iloc[k])
        eq += pos * LOT_T * (px - prev); prev = px; E.append(eq)
        book.add_bar(k, px)
        for x in by.get(k + 1, []):
            book.push_news({kk: x[kk] for kk in ("tradable_from_bar", "category", "sentiment", "window", "strength")})
        nxt = fh.timestamp.iloc[k + 1] if k + 1 < len(fh) else None
        X = book.quick(nxt) if FAST and getattr(strat, "fast_ok", False) else book.frame(nxt)
        if CHECK and getattr(strat, "fast_ok", False):               # parity test: both paths must agree
            import copy
            l2, _ = copy.deepcopy(strat).decide(book.frame(nxt), step=k, total=len(fh), pos=pos, server_completed=completed)
        lots, info = strat.decide(X, step=k, total=len(fh), pos=pos, server_completed=completed)
        if CHECK and getattr(strat, "fast_ok", False) and l2 != lots:
            raise SystemExit(f"PARITY FAIL at step {k}: fast {lots} vs frame {l2} ({info})")
        if lots != pos:
            eq -= abs(lots - pos) * LOT_T * px * 2.5e-4; tr += abs(lots - pos)
            if pos != 0 and (lots == 0 or np.sign(lots) != np.sign(pos)) and held >= 1: completed += 1
            if np.sign(lots) != np.sign(pos): held = 0
            pos = lots
        if pos != 0: held += 1
    E[-1] = eq
    r = np.diff(E) / np.array(E[:-1]); sr = r.mean() / r.std(ddof=1) * math.sqrt(252 * 12) if r.std() > 0 else 0.0
    if verbose:
        log(f"replay {days}d: SR {sr:.2f} return {(eq / 1e6 - 1) * 100:.2f}% completed {completed} lots traded {tr} ({(time.time() - t0) / len(fh) * 1e3:.0f} ms/bar)")
    return sr, eq, completed


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "replay":
        run_replay(a[1], int(a[2]) if len(a) > 2 else 170)
    elif len(a) >= 3:
        tag = a[a.index("--tag") + 1] if "--tag" in a else time.strftime("run_%Y%m%d_%H%M%S")
        run_live(a[0], a[1], a[2], "--dry" in a, tag)
    else:
        sys.exit(__doc__)
