"""muniQuant Qualifier Challenge 8 live bot.

Strategy (v2o - 4 cross-era persistent signals + causal bomb/inversion detector):
- Signal A (Friday pre-open ENERGY_COSTS sentiment, 12/12 half-years positive, 10:00->20:00):
    On Fridays starting at 10:00 (after the flat 08:00-09:00 bars), trade
    -sign(sum of pre_open ENERGY_COSTS sentiments) until 20:00 close, weight W_FRI = 1.0.
- Signal B (Daily Lag-2 Return Reversal, binary sign, negative corr in 12/12 half-years):
    Every day d (08:00->20:00), trade -sign(ret_day[d-2]) * W_D2 (W_D2 = 0.35),
    where ret_day is open(08:00)-to-close(20:00) return. Binary sign matches the step-like decile profile.
- Signal C (Late-Afternoon -> Overnight Bar Reversal, 08:00->09:00 only):
    Fade weighted late-session return (0.25*r17 + 0.5*r18 + 1.0*r19)/1.75 when |sig| >= LATE3_THR (35 bps),
    holding only the 08:00 bar (prev 20:00 close -> 09:00 open), weight W_LATE3 = 0.80.
- Signal D (Causal Daily SMA60 Price-Level Mean Reversion, positive 6/6 years, MC p=0.0035):
    Every day d (08:00->20:00), trade clip(-(day_open[d] - SMA60_prev) / (SMA_SCALE * SMA60_prev), -1, 1) * W_SMA
    (W_SMA = 0.25, SMA60_prev = mean of prior 60 closed days' opens, SMA_SCALE = 0.08).
- Online Regime Detector + Post-2025 Inversion Tilt (strictly causal, closed days < d only):
    Monitors the 2021-2024 Mon(MAC pre_open neg==0), Wed(PRO after_close pos==0), Fri(INV pre_open neg==0)
    pattern over the trailing 60 trading days. When active (n>=4, mean>120 bps, t>4.0, hit>=80%), trades
    the bomb direction (W_BOMB=1.0). When inactive (2025-2026 regime) and pre-08:00 news arrived, applies a
    modest contrarian tilt W_NEG_EVENT=0.30 against the old bomb direction (6/6 rule*year cells positive in
    2025-2026, mean +38.6 bp, median +46.0 bp, t=+2.53, 6/8 quarters positive).
- Combined exposure is clipped to [-1.0, +1.0] * CAPITAL_FRACTION (server enforces <=100% equity and +-20 lots).

Start (from the challenge 8 folder containing muniquant_client.py and history CSVs):
    python3 my_bot.py https://qualifier.muniquant.org <bot key>
"""
from __future__ import annotations

import csv
import math
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import date, timedelta
from getpass import getpass
from pathlib import Path
from typing import Any

import httpx
from muniquant_client import APIError, Client, Rejected

# ---------------- Adjustable Strategy Parameters ----------------
SERVER = "https://qualifier.muniquant.org"
CAPITAL_FRACTION = 1.0       # Maximum total gross fraction of team equity
W_FRI = 1.0                  # Weight for Friday pre-open ENERGY_COSTS reversal
FRI_START_HOUR = "10:00"     # Enter Friday ENERGY_COSTS signal at 10:00 (08:00-09:00 are flat)
W_D2 = 0.35                  # Weight for daily lag-2 return reversal (binary sign)
D2_THR = 0.0                 # Optional deadband threshold on |ret_day[d-2]|
W_LATE3 = 0.80               # Weight for late3 (17/18/19) -> 08:00 reversal
LATE3_THR = 0.0035           # Trigger threshold on |late3| (35 bps)
W_SMA = 0.25                 # Weight for causal daily SMA60 price-level mean reversion
SMA_WINDOW = 60              # Lookback in closed trading days for SMA open mean
SMA_SCALE = 0.08             # Deviation scale (8% -> full W_SMA)
USE_ONLINE_BOMB = True       # Causal detector for Mon/Wed/Fri 2021-2024 news-bomb regime
BOMB_LOOKBACK_DAYS = 60
BOMB_MIN_EVENTS = 4
BOMB_MIN_MEAN = 0.012        # +120 bps aligned mean
BOMB_MIN_T = 4.0
BOMB_MIN_HIT = 0.80
W_BOMB = 1.0
BOMB_NON_EXPOSED = 0.20
W_NEG_EVENT = 0.30           # Contrarian tilt vs Mon/Wed/Fri old bomb when detector is OFF (2025-26: +38.6bp)

HISTORY_DIR = Path(__file__).resolve().parent
USE_EXAMPLES = False
# ----------------------------------------------------------------


def _sgn(sent: str) -> float:
    return 1.0 if sent == "positive" else (-1.0 if sent == "negative" else 0.0)


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


class StrategyState:
    """Maintains causal daily bar/news state seeded from Challenge 8 history CSVs."""

    def __init__(self, history_dir: Path = HISTORY_DIR) -> None:
        self.day_open: dict[str, float] = {}
        self.day_close: dict[str, float] = {}
        self.day_bar_ret: dict[str, dict[str, float]] = defaultdict(dict)  # date -> {"17:00": r, ...}
        self.day_ret_list: deque[tuple[str, str, float]] = deque(maxlen=400)  # (date, weekday, rday)
        self.closed_days: dict[str, dict[str, Any]] = {}  # date -> {weekday, rday, M, P, I}
        self.closed_order: list[str] = []
        self.last_bar_close: float | None = None
        self.last_bar_ts: str | None = None
        self.seen_news: set[tuple] = set()
        self.seen_steps: set[int] = set()

        # Pre-08:00 news aggregated by target tradable date 'YYYY-MM-DD'
        self.ene_pre_s: dict[str, float] = defaultdict(float)
        self.mac_pre_n: dict[str, int] = defaultdict(int)
        self.pro_aft_p: dict[str, int] = defaultdict(int)
        self.inv_pre_n: dict[str, int] = defaultdict(int)
        self.has_ov_news: set[str] = set()  # Guard: empty feed != absent headline

        if history_dir is not None:
            self._load_history(history_dir)

    def _load_history(self, folder: Path) -> None:
        hp = folder / "prices_hourly.csv"
        if hp.exists():
            with hp.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            rows.sort(key=lambda r: r["timestamp"])
            for r in rows:
                ts = r["timestamp"]
                dt, hr = ts[:10], ts[11:16]
                wd = r["weekday"]
                op, cl = float(r["open"]), float(r["close"])
                ret = (cl / op - 1.0) if op > 0 else 0.0
                if hr == "08:00":
                    self.day_open[dt] = op
                self.day_bar_ret[dt][hr] = ret
                self.day_close[dt] = cl
                self.last_bar_close = cl
                self.last_bar_ts = ts
                if hr == "19:00":
                    self._finalize_day(dt, wd)

        np_path = folder / "news.csv"
        if np_path.exists():
            with np_path.open("r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    self.ingest_headline(r)

    def _news_key(self, n: dict) -> tuple:
        return (
            n.get("timestamp", ""),
            n.get("category", ""),
            n.get("sentiment", ""),
            f"{float(n.get('strength', 0.0)):.3f}",
            n.get("window", ""),
            n.get("tradable_from_bar", ""),
        )

    def ingest_headline(self, n: dict) -> None:
        tfb = n.get("tradable_from_bar") or ""
        if len(tfb) < 16:
            return
        k = self._news_key(n)
        if k in self.seen_news:
            return
        self.seen_news.add(k)
        dt = tfb[:10]
        hr = tfb[11:16]
        if hr != "08:00":
            return
        cat = n.get("category", "")
        win = n.get("window", "")
        sent = n.get("sentiment", "")
        if win in ("pre_open", "after_close") and cat and sent:
            self.has_ov_news.add(dt)
        if cat == "ENERGY_COSTS" and win == "pre_open":
            self.ene_pre_s[dt] += _sgn(sent)
        elif cat == "MACRO" and win == "pre_open" and sent == "negative":
            self.mac_pre_n[dt] += 1
        elif cat == "PRODUCTION" and win == "after_close" and sent == "positive":
            self.pro_aft_p[dt] += 1
        elif cat == "INVENTORIES" and win == "pre_open" and sent == "negative":
            self.inv_pre_n[dt] += 1

    def _next_bar_after(self, bar_ts: str) -> tuple[str, str]:
        """Infer the next trading hourly bar timestamp and weekday after `bar_ts`."""
        dt_s, hr_s = bar_ts[:10], int(bar_ts[11:13])
        if hr_s < 19:
            d_obj = date.fromisoformat(dt_s)
            return f"{dt_s} {hr_s + 1:02d}:00", d_obj.strftime("%a")
        d_obj = date.fromisoformat(dt_s) + timedelta(days=1)
        while d_obj.weekday() >= 5:
            d_obj += timedelta(days=1)
        return f"{d_obj.isoformat()} 08:00", d_obj.strftime("%a")

    def ingest_recovered_tick(self, mid: float | None) -> None:
        if mid is None or not self.last_bar_ts:
            return
        nxt_ts, nxt_wd = self._next_bar_after(self.last_bar_ts)
        self.ingest_bar(nxt_ts, nxt_wd, float(mid))

    def _finalize_day(self, dt: str, wd: str) -> None:
        if dt in self.closed_days:
            return
        op = self.day_open.get(dt)
        cl = self.day_close.get(dt)
        if op is None or cl is None or op <= 0:
            return
        rday = cl / op - 1.0
        self.day_ret_list.append((dt, wd, rday))
        self.closed_days[dt] = {
            "weekday": wd,
            "rday": rday,
            "M": 1 if self.mac_pre_n.get(dt, 0) >= 1 else 0,
            "P": 1 if self.pro_aft_p.get(dt, 0) >= 1 else 0,
            "I": 1 if self.inv_pre_n.get(dt, 0) >= 1 else 0,
        }
        self.closed_order.append(dt)

    def ingest_bar(self, bar_ts: str, wd: str, close_price: float) -> None:
        """Record one completed hourly bar (using prev close as bar open)."""
        if not bar_ts or len(bar_ts) < 16 or close_price is None or close_price <= 0:
            return
        if self.last_bar_ts == bar_ts:
            return
        dt, hr = bar_ts[:10], bar_ts[11:16]
        op = self.last_bar_close if self.last_bar_close is not None else close_price
        if hr == "08:00" and dt not in self.day_open:
            self.day_open[dt] = op
        ret = (close_price / op - 1.0) if op > 0 else 0.0
        self.day_bar_ret[dt][hr] = ret
        self.day_close[dt] = close_price
        self.last_bar_close = close_price
        self.last_bar_ts = bar_ts
        if hr == "19:00":
            self._finalize_day(dt, wd)

    def _bomb_signal(self, next_date: str, next_wd: str) -> float:
        if not USE_ONLINE_BOMB or len(self.closed_order) < 30:
            return 0.0
        recent = self.closed_order[-BOMB_LOOKBACK_DAYS:]
        scores: list[float] = []
        for dt in recent:
            rec = self.closed_days[dt]
            if rec["weekday"] == "Mon" and rec["M"] == 0:
                scores.append(-rec["rday"])
            elif rec["weekday"] == "Wed" and rec["P"] == 0:
                scores.append(-rec["rday"])
            elif rec["weekday"] == "Fri" and rec["I"] == 0:
                scores.append(+rec["rday"])
        if len(scores) < BOMB_MIN_EVENTS:
            return 0.0
        m = sum(scores) / len(scores)
        var = sum((x - m) ** 2 for x in scores) / max(1, len(scores) - 1)
        sd = math.sqrt(var)
        t_stat = m / (sd + 1e-9) * math.sqrt(len(scores))
        hit = sum(1 for x in scores if x > 0) / len(scores)
        if m > BOMB_MIN_MEAN and t_stat > BOMB_MIN_T and hit >= BOMB_MIN_HIT:
            if next_wd == "Mon":
                return -1.0 if self.mac_pre_n.get(next_date, 0) == 0 else BOMB_NON_EXPOSED
            if next_wd == "Wed":
                return -1.0 if self.pro_aft_p.get(next_date, 0) == 0 else BOMB_NON_EXPOSED
            if next_wd == "Fri":
                return +1.0 if self.inv_pre_n.get(next_date, 0) == 0 else -BOMB_NON_EXPOSED
        return 0.0

    def compute_target(self, next_bar: str, next_wd: str) -> tuple[float, str]:
        """Return desired exposure [-CAPITAL_FRACTION, +CAPITAL_FRACTION] for `next_bar` and reason string."""
        if not next_bar or len(next_bar) < 16:
            return 0.0, "no_next_bar"
        next_date, next_hr = next_bar[:10], next_bar[11:16]
        parts: list[str] = []
        day_sig = 0.0

        # Signal A: Friday pre-open ENERGY_COSTS reversal (starting at FRI_START_HOUR = 10:00)
        if W_FRI != 0 and next_wd == "Fri" and next_hr >= FRI_START_HOUR:
            es = self.ene_pre_s.get(next_date, 0.0)
            if es != 0:
                s_fri = W_FRI * (-1.0 if es > 0 else 1.0)
                day_sig += s_fri
                parts.append(f"FRI_ENE({es:+.0f})={s_fri:+.2f}")

        # Signal B: Daily lag-2 return reversal (binary sign; [-2] is d-2 for all hours of next_date)
        if W_D2 != 0 and len(self.day_ret_list) >= 2:
            d2_dt, _, r_d2 = self.day_ret_list[-2]
            if abs(r_d2) >= D2_THR and r_d2 != 0.0:
                s_d2 = W_D2 * (-1.0 if r_d2 > 0 else 1.0)
                day_sig += s_d2
                parts.append(f"D2({d2_dt}:{r_d2*1e4:+.0f}bp)={s_d2:+.2f}")

        # Signal D: Causal daily SMA60 price-level mean reversion (prior SMA_WINDOW closed days' opens)
        if W_SMA != 0 and len(self.closed_order) >= SMA_WINDOW:
            d_open_cur = self.day_open.get(next_date, self.last_bar_close)
            if d_open_cur is not None and d_open_cur > 0:
                ma = sum(self.day_open[dt] for dt in self.closed_order[-SMA_WINDOW:]) / SMA_WINDOW
                if ma > 0:
                    dev = (d_open_cur - ma) / ma
                    s_sma = W_SMA * _clip(-dev / SMA_SCALE, -1.0, 1.0)
                    day_sig += s_sma
                    parts.append(f"SMA{SMA_WINDOW}({dev*100:+.1f}%)={s_sma:+.2f}")

        # Online causal bomb detector (or modest post-2025 inversion tilt when inactive & news arrived)
        b_s = self._bomb_signal(next_date, next_wd)
        if b_s != 0:
            day_sig += W_BOMB * b_s
            parts.append(f"BOMB={W_BOMB * b_s:+.2f}")
        elif W_NEG_EVENT != 0 and next_date in self.has_ov_news:
            ev_fade = 0.0
            if next_wd == "Mon" and self.mac_pre_n.get(next_date, 0) == 0:
                ev_fade = +W_NEG_EVENT
            elif next_wd == "Wed" and self.pro_aft_p.get(next_date, 0) == 0:
                ev_fade = +W_NEG_EVENT
            elif next_wd == "Fri" and self.inv_pre_n.get(next_date, 0) == 0:
                ev_fade = -W_NEG_EVENT
            if ev_fade != 0.0:
                day_sig += ev_fade
                parts.append(f"NEG_EV={ev_fade:+.2f}")

        total = day_sig

        # Signal C: Late3 -> 08:00 bar reversal (applies ONLY when next_bar is 08:00)
        if W_LATE3 != 0 and next_hr == "08:00" and len(self.day_ret_list) >= 1:
            prev_dt = self.day_ret_list[-1][0]
            br = self.day_bar_ret.get(prev_dt, {})
            r17 = br.get("17:00", 0.0)
            r18 = br.get("18:00", 0.0)
            r19 = br.get("19:00", 0.0)
            late3 = (0.25 * r17 + 0.5 * r18 + 1.0 * r19) / 1.75
            if abs(late3) >= LATE3_THR:
                s_l3 = W_LATE3 * (-1.0 if late3 > 0 else 1.0)
                total += s_l3
                parts.append(f"LATE3({late3*1e4:+.0f}bp)={s_l3:+.2f}")

        target = _clip(total, -1.0, 1.0) * CAPITAL_FRACTION
        return target, (" ".join(parts) if parts else "flat")


def on_headline(n: dict, clock: dict) -> float | None:
    """Unused placeholder for template compatibility; StrategyState drives decisions in run()."""
    return None


def on_bar(clock: dict) -> float | None:
    """Unused placeholder for template compatibility; StrategyState drives decisions in run()."""
    return None


LOT_TONNES = 25


class OrderWorker:
    """Single-slot, latest-target-wins background executor keeping c.stream() non-blocking.

    Only this thread calls HTTP endpoints during the live session (no concurrent httpx use).
    Uses live tick bid/ask/mid + cached equity/position to eliminate ~3-4 extra GETs per trade
    and 1 GET per 5-lot clip, cutting multi-clip latency ~3x at ~167 ms server RTT.
    """

    def __init__(self, client: Client, account_snapshot: dict[str, Any]) -> None:
        self.c = client
        self.equity = float(account_snapshot.get("equity", 1_000_000.0))
        self.max_clip = max(1, int(account_snapshot.get("max_clip", 5)))
        self.pos_limit = max(1, int(account_snapshot.get("position_limit", 20)))
        self.pos = int(
            account_snapshot["bot"]["position"]
            if "bot" in account_snapshot and isinstance(account_snapshot["bot"], dict)
            else account_snapshot.get("position", 0)
        )
        self._cond = threading.Condition()
        self._pending: dict[str, Any] | None = None
        self._stop = False
        self._dirty = False
        self._retry_wanted = False
        self._keepalive = True
        self._last_cmd: dict[str, Any] | None = None
        self._order_times: deque[float] = deque(maxlen=5)
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def disable_keepalive(self) -> None:
        self._keepalive = False

    def stop(self, timeout: float = 10.0) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=timeout)

    def submit(self, want: float, bid: float | None, ask: float | None, mid: float | None,
               step: Any, bar: str, next_bar: str, next_wd: str, reason: str) -> None:
        with self._cond:
            self._pending = {
                "want": want, "bid": bid, "ask": ask, "mid": mid,
                "step": step, "bar": bar, "next_bar": next_bar, "next_wd": next_wd, "reason": reason,
            }
            self._retry_wanted = False
            self._cond.notify_all()

    def needs_retry(self) -> bool:
        with self._cond:
            return self._retry_wanted

    def _sync_account(self) -> None:
        a = self.c.account()
        self.equity = float(a.get("equity", self.equity))
        self.max_clip = max(1, int(a.get("max_clip", self.max_clip)))
        self.pos_limit = max(1, int(a.get("position_limit", self.pos_limit)))
        self.pos = int(
            a["bot"]["position"]
            if "bot" in a and isinstance(a["bot"], dict)
            else a.get("position", self.pos)
        )
        self._dirty = False

    def _target_lots(self, want: float, bid: float | None, ask: float | None, mid: float | None) -> int:
        frac = _clip(want, -1.0, 1.0)
        if abs(frac) < 1e-12:
            return 0
        price = (ask if frac > 0 else bid) or mid
        if not price or price <= 0:
            return self.pos
        lots = min(int(abs(frac) * self.equity // (price * LOT_TONNES)), self.pos_limit)
        lots = max(0, lots)
        return lots if frac > 0 else -lots

    def _pace(self) -> None:
        # Keep under 5 order actions per second to avoid HTTP 429 backoff stalls.
        if len(self._order_times) == 5:
            wait = 1.02 - (time.monotonic() - self._order_times[0])
            if wait > 0:
                time.sleep(wait)

    def _has_newer_pending(self) -> bool:
        with self._cond:
            return self._pending is not None or self._stop

    def _execute(self, cmd: dict[str, Any]) -> None:
        t0 = time.perf_counter()
        if self._dirty:
            self._sync_account()
        want = cmd["want"]
        lots = self._target_lots(want, cmd["bid"], cmd["ask"], cmd["mid"])
        if lots == self.pos:
            return

        clip = self.max_clip
        fills = 0
        preempted = False
        refusal = ""
        while self.pos != lots:
            if self._has_newer_pending():
                preempted = True
                break
            qty = min(abs(lots - self.pos), clip)
            side = "buy" if lots > self.pos else "sell"
            self._pace()
            self._order_times.append(time.monotonic())
            try:
                resp = self.c.order(side, qty)
                fills += 1
            except Rejected as exc:
                refusal = f" refusal={exc.detail}"
                if qty > 1:
                    clip = max(1, qty // 2)
                    continue
                break
            filled = resp.get("filled")
            if isinstance(filled, int) and not isinstance(filled, bool):
                if filled <= 0:
                    self._dirty = True
                    break
                self.pos += filled if side == "buy" else -filled
            elif isinstance(resp.get("fills"), list):
                fqty = sum(int(f.get("qty", 0)) for f in resp["fills"])
                if fqty <= 0:
                    self._dirty = True
                    break
                self.pos += fqty if side == "buy" else -fqty
            else:
                self._sync_account()

        elapsed = time.perf_counter() - t0
        tag = " PREEMPTED" if preempted else ""
        print(
            f"order step={cmd['step']} {cmd['bar']} -> next={cmd['next_bar']}({cmd['next_wd']}) "
            f"target={want:+.0%} lots={lots} held={self.pos} fills={fills} sec={elapsed:.3f} "
            f"[{cmd['reason']}]{refusal}{tag}",
            flush=True,
        )
        # Idle background equity/position refresh only when no newer tick is waiting.
        if not self._has_newer_pending():
            try:
                self._sync_account()
            except APIError:
                self._dirty = True

    def _loop(self) -> None:
        while True:
            do_ka = False
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait(timeout=8.0 if self._keepalive else None)
                    if self._pending is None and not self._stop and self._keepalive:
                        do_ka = True
                        break
                if self._pending is None and self._stop:
                    return
                if do_ka:
                    cmd = None
                else:
                    cmd = self._pending
                    self._pending = None
                    self._last_cmd = cmd
            if do_ka:
                try:
                    self._sync_account()
                except APIError:
                    self._dirty = True
                continue
            try:
                self._execute(cmd)
            except APIError as exc:
                print(f"order status={exc.status} ({exc.detail}), syncing account", flush=True)
                self._dirty = True
                try:
                    self._sync_account()
                except APIError as exc2:
                    print(f"account sync failed status={exc2.status} ({exc2.detail})", flush=True)
                with self._cond:
                    if self._pending is None:
                        self._retry_wanted = True
            except Exception as exc:
                print(f"order worker error: {exc}", flush=True)
                self._dirty = True
                with self._cond:
                    if self._pending is None:
                        self._retry_wanted = True


def run(url: str, key: str) -> None:
    state = StrategyState(HISTORY_DIR)
    last_target = 0.0
    print(f"loaded history: last_bar={state.last_bar_ts}, closed_days={len(state.closed_order)}, last_close={state.last_bar_close}", flush=True)

    with httpx.Client(
        base_url=url, timeout=8, limits=httpx.Limits(keepalive_expiry=60)
    ) as http, Client(url, key, http=http) as c:
        acct = c.account()  # Warm up TLS & seed cached equity/pos/limits before stream starts.
        worker = OrderWorker(c, acct)
        last_target = 0.0 if worker.pos == 0 else float("nan")
        # Mid-session backfill: if the session is already running, replay all elapsed news & ticks.
        try:
            mkt = c.market()
            if mkt.get("state") == "running":
                all_news = c.news()
                for n in all_news:
                    state.ingest_headline(n)
                hist_ticks = (c.ticks(-1) or {}).get("ticks") or []
                hist_ticks.sort(key=lambda t: t.get("step", -1))
                for t in hist_ticks:
                    st_i = t.get("step")
                    if st_i is None or st_i in state.seen_steps:
                        continue
                    state.seen_steps.add(st_i)
                    for n in t.get("news") or []:
                        state.ingest_headline(n)
                    state.ingest_recovered_tick(t.get("mid"))
                print(
                    f"mid-session backfill: news={len(all_news)} ticks={len(hist_ticks)} "
                    f"last_bar={state.last_bar_ts} closed_days={len(state.closed_order)} last_close={state.last_bar_close}",
                    flush=True,
                )
        except APIError as exc:
            print(f"backfill warning: {exc}", flush=True)
        print(
            f"account ready: equity={worker.equity:,.2f} pos={worker.pos} "
            f"max_clip={worker.max_clip} limit={worker.pos_limit}",
            flush=True,
        )
        worker.start()
        try:
            print("connected, waiting for the session ...", flush=True)
            for msg in c.stream():
                kind = msg.get("type")
                if kind == "finished":
                    break
                if kind == "snapshot":
                    for n in msg.get("news") or []:
                        state.ingest_headline(n)
                    if msg.get("state") == "ready":
                        q = msg.get("qualifier") or {}
                        print(f"snapshot ready: next_bar={q.get('next_bar')} news_count={len(msg.get('news') or [])}", flush=True)
                    continue
                if kind != "tick":
                    continue
                worker.disable_keepalive()  # Keepalive no longer needed once ticks begin.

                step = msg.get("step")
                if step is not None:
                    if step in state.seen_steps:
                        continue
                    state.seen_steps.add(step)

                for n in msg.get("news") or []:
                    state.ingest_headline(n)

                mid = msg.get("mid")
                clock = msg.get("qualifier") or {}
                bar = clock.get("bar") or ""
                wd = clock.get("weekday") or ""
                if msg.get("recovered"):
                    state.ingest_recovered_tick(mid)
                    continue

                if mid is not None and bar:
                    state.ingest_bar(bar, wd, float(mid))

                next_bar = clock.get("next_bar") or ""
                next_wd = clock.get("next_weekday") or ""
                if not next_bar:
                    continue

                want, reason = state.compute_target(next_bar, next_wd)
                # Act on 08:00 (open), 09:00 (exit 08:00-only reversal), 10:00 (Fri ENE), change, or retry.
                changed = math.isnan(last_target) or abs(want - last_target) > 1e-6
                if changed or worker.needs_retry():
                    last_target = want
                    worker.submit(
                        want,
                        msg.get("bid"),
                        msg.get("ask"),
                        float(mid) if mid is not None else None,
                        step,
                        bar,
                        next_bar,
                        next_wd,
                        reason,
                    )
        finally:
            worker.stop(timeout=10.0)
        try:
            a = c.account()
            print(
                f"session over, equity={a.get('equity')} position={a.get('position')} "
                f"completed_trades={a.get('completed_trades')}",
                flush=True,
            )
        except APIError as exc:
            print(f"session over (account fetch failed: {exc})", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 3:
        sys.exit("usage: python3 my_bot.py [qualifier URL] [bot key]")
    run(
        sys.argv[1] if len(sys.argv) > 1 else SERVER,
        sys.argv[2] if len(sys.argv) > 2 else getpass("Bot key (hidden) "),
    )
