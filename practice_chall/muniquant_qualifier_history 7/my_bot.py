"""Challenge 7 only. Based on qualifier_bot_template.py. Run with --live and a hidden key prompt."""
from __future__ import annotations

import argparse
import getpass
import hashlib
import logging
import sys
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import httpx
from muniquant_client import APIError, Client, Unauthorized

USE_EXAMPLES = False
SERVER = "https://qualifier.muniquant.org"
ROOT = Path(__file__).resolve().parent
DAILY_SHA256 = "4720fdf482641e30f10ac7baa090f9bbe5326cfa8e09735ecb0f78b9b77bf6f3"
FIRST = date(2026, 12, 22)
STEPS = 170 * 12
BASE_LOTS, BOOST, CAP = 2, 2, 5
ENTRY, EXIT = 14, 16
RETAIN = 2  # carry only this many existing lots for the 16:00 bar after a 13:xx report
LOG = logging.getLogger("challenge7")


class Strategy:
    """News is delivered before the first tradable bar. Sets make repeats harmless."""
    def __init__(self):
        self.flags = defaultdict(set)

    def on_headline(self, n):
        if n.get("sentiment") != "positive":
            return
        bar = n.get("tradable_from_bar") or ""
        if len(bar) < 16 or not bar[11:13].isdigit():
            return
        day, hour = bar[:10], int(bar[11:13])
        if n.get("category") == "PHYSICAL_DEMAND" and n.get("window") == "pre_open" and hour == 8:
            self.flags[day].add("demand")
        if n.get("category") == "ANALYST_RESEARCH" and n.get("window") == "intraday" and 11 <= hour <= 14:
            self.flags[day].add(hour)

    def on_bar(self, clock, version=3):
        """Return a target in whole lots. None leaves this bot's position unchanged."""
        bar = clock.get("next_bar") or ""
        if len(bar) < 16 or not bar[11:13].isdigit():
            return None
        hour = int(bar[11:13])
        flags = self.flags.get(bar[:10], set())
        # A 12:xx report becomes tradable at 13:00. Buy half then, the rest at 14:00.
        report = max(flags & {11, 12, 13, 14}, default=0)
        if not report:
            return 0
        lots = min(CAP, BASE_LOTS + BOOST * (int(report == 14) + int("demand" in flags)))
        if version >= 3:
            if report == 11:
                lots //= 2
            if report == 13 and hour in (ENTRY - 1, ENTRY + 1):
                return lots // 2
        if hour == ENTRY:
            return lots
        if hour == EXIT and report == 14 and version >= 2:
            return RETAIN
        return None if ENTRY < hour < EXIT else 0


def bar_at(step):
    day, hour = divmod(step, 12)
    d = FIRST + timedelta(days=day + 2 * ((day + FIRST.weekday()) // 5))
    return f"{d} {8 + hour:02}:00"


def verify(c):
    daily = (ROOT / "prices_daily.csv").read_bytes()
    if hashlib.sha256(daily).hexdigest() != DAILY_SHA256:
        raise SystemExit("Local history is not the challenge 7 download.")
    response = c.http.get("/data/history/prices_daily.csv", timeout=30,
                          headers={"X-API-Key": c.api_key})
    if response.status_code != 200 or response.content.splitlines() != daily.splitlines():
        raise SystemExit("Active history does not match challenge 7. No orders sent.")
    market = c.market()
    clock = market.get("qualifier") or {}
    step = market.get("step")
    if (market.get("state") not in ("ready", "running") or market.get("total_steps") != STEPS
            or not isinstance(step, int) or not -1 <= step < STEPS - 1
            or clock.get("next_bar") != bar_at(step + 1) or clock.get("session") != 1):
        raise SystemExit("No matching open challenge 7 session.")
    account = c.account()
    if not (account.get("bot") or {}).get("active"):
        raise SystemExit("An active bot key is required.")
    LOG.info("History matched. State %s, starts in %ss, team equity $%.2f, bot lots %s",
             market["state"], market.get("starts_in"), account["equity"], account["bot"]["position"])
    return market


class Trader:
    def __init__(self, client):
        self.c = client
        self.strategy = Strategy()
        self.last = -1
        self.round = None
        self.pos = None
        self.active = False
        self.synced_day = None
        self.equity = 0
        self.actions = 0
        self.entry_equity = None
        self.wins = self.closed = 0

    def sync(self):
        a = self.c.account()
        bot = a.get("bot") or {}
        if not isinstance(bot.get("position"), int):
            raise RuntimeError("Missing bot position. Stopping.")
        self.pos = bot["position"]
        self.active = bool(bot.get("active"))
        self.equity = float(a.get("equity") or 0)
        if self.pos == 0 and self.entry_equity is not None:
            change = self.equity - self.entry_equity
            if change != 0:
                self.closed += 1
                self.wins += int(change > 0)
                LOG.info("Flat. Team equity $%.2f, change %+.2f, positive round trips %d/%d",
                         self.equity, change, self.wins, self.closed)
            self.entry_equity = None
        return a

    def trade(self, target, bar):
        diff = target - self.pos
        if not diff:
            return
        side, qty = ("buy" if diff > 0 else "sell"), min(5, abs(diff))
        # Never repeat an ambiguous POST. Read this bot's position on the next live tick.
        if target and not self.pos:
            self.entry_equity = self.equity
        self.pos = None
        start = time.monotonic()
        response = self.c.order(side, qty)
        self.actions += 1
        LOG.info("%s %s %d target=%d filled=%s response=%.0fms", bar, side, qty, target,
                 response.get("filled", "?"), 1000 * (time.monotonic() - start))

    def process(self, msg):
        kind = msg.get("type")
        if kind == "finished" or msg.get("state") == "finished" or msg.get("finished"):
            return False
        if kind not in ("snapshot", "hello", "tick"):
            return True
        if msg.get("round") is not None:
            if self.round is not None and msg["round"] != self.round:
                raise RuntimeError("Round changed. Stopping.")
            self.round = msg["round"]
        for n in msg.get("news") or ():
            if isinstance(n, dict):
                self.strategy.on_headline(n)
        if kind != "tick":
            self.pos = self.synced_day = None
            LOG.info("Feed %s, state=%s step=%s", kind, msg.get("state"), msg.get("step"))
            return True
        step = msg.get("step")
        if not isinstance(step, int) or step <= self.last:
            return True
        self.last = step
        if msg.get("recovered") or msg.get("state") not in (None, "running"):
            return True
        if step == 0:
            LOG.info("Session running. First clock %s", msg.get("qualifier"))
        if step >= STEPS - 1:
            return True  # await the server's final settlement
        clock = msg.get("qualifier") or {}
        bar = clock.get("next_bar")
        if not bar:
            return True
        if bar != bar_at(step + 1) or clock.get("session", 1) != 1:
            raise RuntimeError(f"Unexpected challenge clock at step {step}, {bar}. Stopping.")
        day, hour = bar[:10], int(bar[11:13])
        # Refresh bot holdings before entry and warm the HTTP connection ahead of the signal.
        if hour == 11 or self.pos is None:
            self.sync()
            self.synced_day = day
        if step % 120 == 2:
            LOG.info("Day %d/170, equity $%.2f, bot lots %d, actions %d",
                     step // 12 + 1, self.equity, self.pos, self.actions)
        target = self.strategy.on_bar(clock)
        if target is None or not self.active:
            return True
        if hour > ENTRY:
            # After 14:00 only reduce. Never reopen after a missed fill.
            target = min(target, max(0, self.pos))
        elif target:
            adding = hour == ENTRY and 13 in self.strategy.flags.get(day, set())
            if (self.pos and not adding) or self.synced_day != day or not msg.get("mid"):
                return True
            target = min(target, int(max(0, self.equity) / (25 * float(msg["mid"]) * 1.00025)))
        self.trade(target, bar)
        if target and self.pos is None:
            # Reconcile immediately, before another order could be due in 0.5 seconds.
            self.sync()
        return True


def run(key, live):
    limits = httpx.Limits(keepalive_expiry=20)
    with httpx.Client(base_url=SERVER, timeout=4, limits=limits) as http:
        with Client(SERVER, key, http=http, retries=0) as c:
            market = verify(c)
            if not live:
                return
            trader = Trader(c)
            LOG.info("connected, waiting for the session ... v3, staggered noon entries, retaining %d lots after late reports", RETAIN)
            # Do not follow the team into a later challenge, even after a reconnect.
            deadline = time.monotonic() + float(market.get("starts_in") or 0) + STEPS * 0.5 + 180
            for msg in c.stream(give_up_after=120):
                if time.monotonic() > deadline:
                    raise RuntimeError("Challenge 7 session timed out.")
                try:
                    if not trader.process(msg):
                        break
                except Unauthorized:
                    raise
                except APIError as exc:
                    trader.pos = None
                    LOG.warning("Step %d HTTP %s %s, reconciling on next tick", trader.last, exc.status, exc.path)
            c.retries = 3
            a = trader.sync()
            LOG.info("Positive equity changes over observed trades %d/%d", trader.wins, trader.closed)
            LOG.info("Session over. Team equity $%.2f, PnL $%.2f, completed trades %s, bot lots %s",
                     a["equity"], a["pnl"], a.get("completed_trades"), trader.pos)
            q = c.market().get("qualifier") or {}
            LOG.info("Final statistics %s", {k: v for k, v in q.items()
                     if any(s in k.lower() for s in ("sharpe", "return", "trade", "score"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="place simulated orders after verification")
    args = parser.parse_args()
    handlers = [logging.StreamHandler(sys.stdout)]
    if args.live:
        import fcntl
        logfile = logging.FileHandler(ROOT / "challenge7.log")
        try:
            fcntl.flock(logfile.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another challenge 7 bot is already running.")
        handlers.append(logfile)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    run(getpass.getpass("Bot key: ").strip(), args.live)
