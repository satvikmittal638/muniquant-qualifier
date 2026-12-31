"""Launch a single Challenge 6 run. The key only travels through an anonymous pipe."""
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from getpass import getpass
from pathlib import Path

from my_bot import trade
from muniquant_client import Client, ServerUnavailable

ROOT = Path(__file__).resolve().parent
URL = "https://qualifier.muniquant.org"
LOG = ROOT / "session.log"


def note(message):
    print(datetime.now().isoformat(timespec="seconds"), message, flush=True)


class PositionChanged(Exception):
    pass


class Session(Client):
    expected = 0
    uncertain = None
    shared = False
    saw_tick = False

    def position(self):
        pos = super().position()
        if self.uncertain is not None and pos == self.uncertain:
            self.expected = pos
        self.uncertain = None
        if self.shared and pos != self.expected:
            raise PositionChanged(f"Expected {self.expected} lots, found {pos}. No further orders.")
        return pos

    def order(self, side, qty):
        target = self.expected + (qty if side == "buy" else -qty)
        try:
            result = super().order(side, qty)
        except ServerUnavailable:
            self.uncertain = target
            raise
        self.expected = target
        return result

    def stream(self):
        for msg in super().stream():
            kind = msg.get("type")
            if kind in ("snapshot", "hello"):
                note(f"Feed {kind}, state {msg.get('state')}, step {msg.get('step')}")
            if kind == "tick" and not self.saw_tick:
                self.saw_tick = True
                note("First tick received")
            yield msg

    def verify(self):
        market = self.market()
        start = market.get("start_at")
        if market.get("state") != "ready" or not start or start < time.time():
            raise RuntimeError("Session is not in the scheduled waiting period")
        if (market.get("qualifier") or {}).get("next_bar") != "2026-12-21 08:00":
            raise RuntimeError("Unexpected opening date")
        for filename in ("prices_daily.csv", "prices_hourly.csv", "news.csv"):
            r = self.http.get("/data/history/" + filename, headers={"X-API-Key": self.api_key}, timeout=30)
            if r.status_code != 200 or r.content.splitlines() != (ROOT / filename).read_bytes().splitlines():
                raise RuntimeError("Challenge history mismatch")
        account = self.account()
        self.shared = "bot" not in account
        if account.get("position") != 0 or account.get("open_orders") or self.position():
            raise RuntimeError("Account is not flat")
        note(f"Challenge 6 verified, shared key={self.shared}, flat, starts {datetime.fromtimestamp(start)}")
        return start


def worker():
    key = sys.stdin.readline().strip()
    sys.stdin.close()
    if not key:
        return
    with Session(URL, key, retries=0, timeout=5) as c:
        start = c.verify()
        if shutil.which("caffeinate"):
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL)
        # Bound the lifetime even if connectivity is lost or the feed stalls.
        import signal
        signal.alarm(max(1, int(start - time.time()) + 1800))
        trade(c, log=note)
        a = c.account()
        note(f"Final equity {a.get('equity')}, completed trades {a.get('completed_trades')}, position {a.get('position')}")


def launch():
    key = getpass("Qualifier key (hidden): ").strip()
    if not key:
        raise SystemExit("Missing key")
    with LOG.open("x") as out:
        os.fchmod(out.fileno(), 0o600)
        child = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker"],
                                 cwd=ROOT, stdin=subprocess.PIPE, stdout=out, stderr=out,
                                 text=True, start_new_session=True)
        child.stdin.write(key + "\n")
        child.stdin.close()
    print(f"Session process {child.pid}, status in {LOG}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        try:
            worker()
        except (PositionChanged, RuntimeError) as exc:
            note(f"Stopped. {exc}")
            sys.exit(1)
        except Exception as exc:
            note(f"Stopped. {type(exc).__name__}")
            sys.exit(1)
    else:
        launch()
