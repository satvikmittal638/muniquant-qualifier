"""One local, explicitly armed execution process for the locked December 18 policy."""

import argparse
import getpass
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd

from harness.bot import URL, Writer, preflight, sender_lock
from harness.client import official
from harness.clock import grouped, merge_news, next_bar, stamp
from harness.common import MARKET, append, digest, read, write

from .access import retrieve, save
from .adaptive import RULE, AdaptivePolicy, warm
from .adaptive_check import INCUMBENT, signature
from .adaptive_check import validate as validate_adaptive
from .context import PREVIOUS
from .context_check import check, release_id
from .feature_check import fingerprint, validate
from .research import CHALLENGE, OUT, source
from .rules import FINALISTS
from .verify import identity, passed

NAME = "Dec18-News"
SESSIONS = OUT.parent / "sessions"
FIRST = "2026-12-18 08:00"


def checked_plan():
    h = source(True)
    lock = read(OUT / "lock.json")
    plan = read(OUT / "selection.json")
    if lock != identity(h) or digest(lock) != plan["lock"] or not plan["parity"]:
        raise ValueError("Changed release or missing validation")
    rows = pd.read_csv(OUT / "held_out.csv")
    dev = pd.read_csv(OUT / "development_folds.csv")

    def qualifies(n):
        return (
            len(rows[rows.rule == n]) == 4
            and len(dev[dev.rule == n]) == 28
            and passed(dev, n)
            and passed(rows, n)
        )

    selected = next((n for n in FINALISTS if qualifies(n)), None)
    if (
        selected != "staged"
        or selected != plan["rule"]
        or next_bar(stamp(h.bars.index[-1])) != FIRST
    ):
        raise ValueError("No matching approved rule")
    upgrade = read(OUT / "feature_plan.json")
    if (
        upgrade["fingerprint"] != fingerprint()
        or upgrade["base"] != selected
        or upgrade["rule"] != PREVIOUS
        or upgrade["replay_bars"] != 8 * 2040
        or any(upgrade["evidence"][s]["lift"] <= 0 for s in ("base", "fees", "delay", "stress"))
    ):
        raise ValueError("Invalid news policy evidence")
    validate(pd.read_csv(OUT / "feature_folds.csv"))
    final = read(OUT / "context_plan.json")
    if (
        final["fingerprint"] != release_id()
        or final["base"] != PREVIOUS
        or final["rule"] != INCUMBENT
        or final["replay_bars"] != 8 * 2040
        or any(final["evidence"][s]["lift"] <= 0 for s in ("base", "fees", "delay", "stress"))
    ):
        raise ValueError("Invalid context evidence")
    check(pd.read_csv(OUT / "context_folds.csv"))
    chosen = read(OUT / "adaptive_plan.json")
    if (
        chosen["fingerprint"] != signature()
        or chosen["base"] != INCUMBENT
        or chosen["rule"] != RULE
        or chosen["replay_bars"] != 8 * 2040
        or any(
            chosen["evidence"][s][n]["lift"] <= 0
            for s in ("base", "fees", "delay", "stress")
            for n in ("3", "8")
        )
    ):
        raise ValueError("Invalid adaptive policy evidence")
    validate_adaptive(pd.read_csv(OUT / "adaptive_folds.csv"))
    return h, dict(chosen, lock=plan["lock"])


def readiness_id():
    return digest(
        {
            p.name: digest(p.read_bytes())
            for p in [
                Path(__file__),
                Path(__file__).with_name("access.py"),
                Path(__file__).with_name("adaptive.py"),
                Path(__file__).with_name("adaptive_check.py"),
                OUT / "adaptive_plan.json",
                OUT / "adaptive_summary.csv",
                OUT / "adaptive_folds.csv",
                Path(__file__).with_name("context.py"),
                Path(__file__).with_name("context_check.py"),
                OUT / "context_plan.json",
                OUT / "context_summary.csv",
                OUT / "context_folds.csv",
                Path(__file__).with_name("rehearse.py"),
                Path(__file__).with_name("news.py"),
                Path(__file__).with_name("feature_check.py"),
                OUT / "feature_plan.json",
                OUT / "feature_folds.csv",
                OUT / "feature_summary.csv",
                OUT / "selection.json",
                OUT / "lock.json",
                OUT / "held_out.csv",
                OUT / "development_folds.csv",
            ]
        }
    )


def ensure_free(c, own=None):
    response = c.request("GET", "/bots")
    bots = response if isinstance(response, list) else response["bots"]
    for b in bots:
        if b["position"] or (b["online"] and b["active"] and b["name"] != own):
            raise ValueError("Team bot already in use")
    return bots


def connection(key):
    # Keep order connections warm between decisions.
    return httpx.Client(
        base_url=URL,
        timeout=5,
        limits=httpx.Limits(keepalive_expiry=20),
        headers={"X-API-Key": key},
    )


def time_offset(c):
    samples = []
    for _ in range(3):
        before = time.time()
        m = c.market()
        after = time.time()
        samples.append((after - before, (after + before) / 2 - m["ts"]))
    latency, offset = min(samples)
    print(f"Clock calibrated, minimum request RTT {latency * 1000:.0f} ms", flush=True)
    return offset


class TickWriter(Writer):
    def refresh(self):
        # When a periodic GET and a pre-order GET coincide, reuse that same
        # confirmed snapshot once, within the current tick, before any submission.
        if self.reuse and self.clock() - self.checked < 0.02 and self.pending is None:
            self.reuse = False
            return True
        self.reuse = False
        return super().refresh()

    reuse = False

    def route(self, msg, target, fresh):
        self.reuse = False
        if (
            target != self.position
            and self.clock() - self.checked > 2
            and not self.pending
            and self.enabled
        ):
            if not self.refresh():
                return
            self.reuse = True
        try:
            super().route(msg, target, fresh)
        finally:
            self.reuse = False


class Dispatcher:
    """A recovered tick advances the signal only. A fresh tick may change lots."""

    def __init__(
        self, client, history, first, initial, account, log, enabled, clock=time.monotonic
    ):
        self.model = AdaptivePolicy(history.bars, first, initial, warm(history))
        self.writer = TickWriter(client, log, enabled, MARKET, account, clock=clock)
        self.log = log
        self.last_target = None
        self.recovered = 0

    def accept(self, msg, fresh, folder):
        pred = self.model.on_bar(msg)
        if msg.get("recovered"):
            self.recovered += 1
            self.writer.checked = float("-inf")
            return
        if pred is None:
            return
        target = pred[RULE]
        if abs(target) > 2:
            raise AssertionError("Size cap")
        w = self.writer
        if not fresh():
            self.log(
                dict(
                    kind="skipped",
                    step=msg["step"],
                    reason="stale or unauthenticated",
                    target=target,
                )
            )
            return
        if (folder / "FLATTEN").exists() and w.enabled:
            (folder / "PAUSE").touch()
            w.flatten(msg["step"])
            if w.state == "PAUSED" and w.position == 0:
                (folder / "FLATTEN").rename(folder / f"flatten-{msg['step']}.done")
            return
        if (folder / "PAUSE").exists():
            w.transition("PAUSED", "local pause")
            return
        if w.state == "PAUSED":
            w.transition("READY", "local resume")

        def allowed():
            return fresh() and not (folder / "PAUSE").exists() and not (folder / "FLATTEN").exists()

        w.route(msg, target, allowed)
        self.log(
            dict(
                kind="decision",
                step=msg["step"],
                bar=self.model.bar,
                target=target,
                position=w.position,
                state=w.state,
                pair=self.model.pair,
                pre_macro=self.model.macro,
                rare_production=self.model.production,
                staged=pred["staged"],
                context=self.model.context,
                cap=self.model.cap,
                previous=pred[PREVIOUS],
                consensus=self.model.consensus,
                rare=self.model.rare,
                calendar=self.model.calendar,
                calendar_score=self.model.score,
                volume_confirmed=self.model.confirmed,
            )
        )
        self.last_target = target


def session(c, team, h, plan, folder, enabled):
    account = c.account()
    market = c.market()
    preflight(team, market, account, CHALLENGE, FIRST)
    offset = time_offset(c)
    pending = grouped(h.news).get(FIRST, [])
    engine = None
    round_id = None

    def log(row):
        append(folder / "events.jsonl", dict(row, wall=time.time()))
        if row["kind"] in (
            "intent",
            "fill",
            "refusal",
            "reconciled",
            "veto",
            "state",
            "flatten_result",
        ):
            print(
                row["kind"],
                row.get("step", ""),
                row.get("side", ""),
                row.get("qty", ""),
                row.get("state", ""),
                row.get("reason", ""),
                row.get("status", ""),
                row.get("response", {}).get("filled", ""),
                flush=True,
            )

    def reconnect(_):
        c.feed_account = None
        if engine:
            engine.writer.checked = float("-inf")
        log(dict(kind="disconnected"))

    def checkpoint(state):
        write(
            folder / "status.json",
            dict(
                state=state,
                step=engine.model.step if engine else -1,
                position=engine.writer.position if engine else 0,
                received_at=time.time(),
                recovered=engine.recovered if engine else 0,
                challenge=CHALLENGE,
                rule=plan["rule"],
            ),
        )

    print("Session", folder, flush=True)
    done = False
    for msg in c.stream(until_done=True, on_reconnect=reconnect, give_up_after=60):
        arrival = time.monotonic()
        kind = msg["type"]
        if (folder / "STOP").exists():
            checkpoint("STOPPED")
            raise RuntimeError("Stopped locally. Verify any remaining exposure")
        if kind == "finished" or (kind in ("hello", "snapshot") and msg.get("state") == "finished"):
            done = True
            break
        if kind == "status":
            checkpoint(msg.get("state"))
            continue
        if kind == "hello":
            if engine is None or msg["round"] != round_id:
                raise RuntimeError("Unexpected feed after reconnect")
            continue
        if kind == "snapshot":
            if engine is None and msg["step"] == -1 and msg["state"] == "ready":
                round_id = msg["round"]
                initial = merge_news(
                    pending, [e for e in msg.get("news", []) if e.get("tradable_from_bar") == FIRST]
                )
                engine = Dispatcher(c, h, FIRST, initial, account, log, enabled)
                log(dict(kind="initial", news=initial))
                print("Connected, waiting for the session. Orders enabled", enabled, flush=True)
                checkpoint("READY")
            elif engine and msg["round"] == round_id and msg["step"] >= engine.model.step:
                history = msg.get("history", [])
                if len(history) <= msg["step"]:
                    raise RuntimeError("Missing snapshot prices")
                if msg["step"] > engine.model.step:
                    events = c.news()
                    for i in range(engine.model.step + 1, msg["step"] + 1):
                        following = next_bar(engine.model.bar)
                        recovered = dict(
                            step=i,
                            mid=history[i],
                            recovered=True,
                            news=[e for e in events if e["tradable_from_bar"] == following],
                        )
                        log(dict(kind="tick", message=recovered))
                        engine.accept(recovered, lambda: False, folder)
            else:
                raise RuntimeError("Unknown round or late startup")
            continue
        if kind != "tick":
            continue
        if not engine or msg["round"] != round_id:
            raise RuntimeError("No valid session snapshot")
        log(
            dict(
                kind="tick",
                message={
                    k: msg.get(k)
                    for k in (
                        "step",
                        "ts",
                        "mid",
                        "volume",
                        "qualifier",
                        "news",
                        "recovered",
                        "finished",
                    )
                },
            )
        )

        def fresh(msg=msg, arrival=arrival):
            return (
                bool(c.feed_account)
                and msg.get("state") == "running"
                and not msg.get("finished")
                and not msg.get("recovered")
                and bool((msg.get("qualifier") or {}).get("next_bar"))
                and time.monotonic() - arrival < 0.40
                and abs(time.time() - offset - msg.get("ts", 0)) < 0.40
            )

        try:
            engine.accept(msg, fresh, folder)
        except (official.ServerUnavailable, official.RateLimited):
            engine.writer.checked = float("-inf")
            log(dict(kind="account_error", step=msg["step"]))
        if engine.writer.state == "HALTED":
            checkpoint("HALTED")
            raise RuntimeError("Order writer halted. Check team account")
        if msg.get("finished") or msg["step"] == 2039:
            done = True
            break
        if msg["step"] % 12 == 0 or engine.writer.position:
            checkpoint(engine.writer.state)
        if msg["step"] % 120 == 0:
            print(
                "Step",
                msg["step"],
                "lots",
                engine.writer.position,
                "trades",
                engine.writer.account.get("completed_trades"),
                flush=True,
            )
    if not done:
        raise RuntimeError("Feed ended prematurely")
    time.sleep(1)
    end = c.account()
    result = {k: end.get(k) for k in ("position", "equity", "completed_trades", "trades", "pnl")}
    write(folder / "result.json", result)
    checkpoint("FINISHED")
    print("Settled", result, flush=True)


def named_key(master, bots, create):
    matches = [b for b in bots if b["name"] == NAME]
    key = retrieve(NAME)
    if create:
        if matches or key:
            raise ValueError("Identity exists. Use --trade-existing")
        key = master.request("POST", "/bots", json_body=dict(name=NAME), retry=False)["api_key"]
        save(NAME, key)
    elif not key or len(matches) != 1 or not matches[0]["active"]:
        raise ValueError("Missing or inactive dedicated bot")
    return key


def launch(create=False, existing=False, *, personal=None):
    history, plan = checked_plan()
    proof = read(OUT / "mock.json")
    if proof["id"] != readiness_id() or not proof["passed"]:
        raise ValueError("Mock rehearsal required")
    if personal is None:
        personal = getpass.getpass("Credential: ")
    if not personal:
        raise ValueError("Missing credential")
    with sender_lock(), connection(personal) as transport:
        master = official.Client(URL, personal, http=transport, retries=0)
        team = master.request("GET", "/team")
        market = master.market()
        a = master.account()
        if (
            team["active"] != CHALLENGE
            or team["phase"] != "analysis"
            or market["state"] != "ready"
            or market["qualifier"]["next_bar"] != FIRST
        ):
            raise ValueError("Wrong team phase")
        if (
            a["position"]
            or a["open_orders"]
            or a.get("stop")
            or a.get("take_profit")
            or a.get("trades")
        ):
            raise ValueError("Shared account already in use")
        bots = ensure_free(master)
        if not (create or existing):
            print("Ready", team["live_in"], "seconds left. No changes made.")
            return
        key = named_key(master, bots, create)
        folder = SESSIONS / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        folder.mkdir(parents=True)
        write(folder / "selection.json", plan)
        with connection(key) as conn:
            bot = official.Client(URL, key, http=conn, retries=0)
            account = bot.account()
            preflight(team, market, account, CHALLENGE, FIRST)
            if account["bot"]["name"] != NAME:
                raise ValueError("Unexpected dedicated bot")
            print("Dedicated bot verified", NAME, plan["rule"], folder, flush=True)
            # Recheck the team and account just before the clock starts.
            while team["phase"] == "analysis" and team["live_in"] > 75:
                if (folder / "STOP").exists():
                    return
                write(
                    folder / "status.json",
                    dict(
                        state="WAITING",
                        live_at=team["live_at"],
                        checked=time.time(),
                        bot=NAME,
                        rule=plan["rule"],
                    ),
                )
                time.sleep(min(45, team["live_in"] - 74))
                try:
                    team = master.request("GET", "/team")
                except (official.ServerUnavailable, official.RateLimited):
                    time.sleep(1)
                    team = master.request("GET", "/team")
                if team.get("active") != CHALLENGE:
                    raise ValueError("Challenge changed")
            if (folder / "STOP").exists():
                return
            ensure_free(master, NAME)
            if bot.account().get("trades"):
                raise ValueError("Team account already traded during countdown")
            session(bot, team, history, plan, folder, True)
            for _ in range(5):
                final = master.request("GET", "/team")
                result = next(t.get("result") for t in final["challenges"] if t["id"] == CHALLENGE)
                if result:
                    write(folder / "team_result.json", result)
                    print("Team result", result, flush=True)
                    break
                time.sleep(2)


def background():
    """Run one existing bot for this challenge only. Keep the credential off disk and argv."""
    secret = getpass.getpass("Credential: ")
    if not secret:
        raise ValueError("Missing credential")
    SESSIONS.mkdir(exist_ok=True)
    logfile = SESSIONS / datetime.now(UTC).strftime("run-%Y%m%dT%H%M%SZ.log")
    with logfile.open("x") as stream:
        proc = subprocess.Popen(
            [
                "/usr/bin/caffeinate",
                "-i",
                sys.executable,
                "-u",
                "-m",
                "challenges.challenge_03.bot.live",
                "--trade-existing",
                "--worker",
            ],
            cwd=SESSIONS.parents[3],
            stdin=subprocess.PIPE,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
    with proc.stdin:
        proc.stdin.write(secret + "\n")
    print("One-round worker", proc.pid, "log", logfile, flush=True)
    for _ in range(100):
        if proc.poll() is not None:
            raise RuntimeError("Worker stopped during preflight. Check the run log.")
        if "Dedicated bot verified" in logfile.read_text():
            print("Verified", NAME, RULE, flush=True)
            return
        time.sleep(0.25)
    raise RuntimeError("Still waiting for preflight. Check the existing process before retrying.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--create-and-trade", action="store_true")
    mode.add_argument("--trade-existing", action="store_true")
    process = parser.add_mutually_exclusive_group()
    process.add_argument("--background", action="store_true")
    process.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.background or args.worker) and not args.trade_existing:
        parser.error("Background execution requires --trade-existing")
    try:
        if args.background:
            background()
        else:
            credential = sys.stdin.readline().strip() if args.worker else None
            launch(args.create_and_trade, args.trade_existing, personal=credential)
    except official.APIError as error:
        raise SystemExit(
            f"Broker error {error.status} at {error.path}. Check account before restarting."
        ) from None
