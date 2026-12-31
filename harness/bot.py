"""Explicitly armed adapter for future sessions. Offline commands never construct a network client."""

import fcntl
import os
import queue
import threading
import time
import uuid
from contextlib import contextmanager

from .client import official
from .clock import grouped, merge_news, next_bar, stamp
from .common import BARS, MARKET, ROUNDS, append, read, write
from .execution import Pacer, clip_order, limited_target
from .replay import StreamEngine, readiness, warm

URL = "https://qualifier.muniquant.org"


@contextmanager
def sender_lock():
    with (ROUNDS / "sender.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def preflight(team, market, account, challenge, first):
    if team.get("active") != challenge:
        raise ValueError("Unexpected team challenge")
    if market.get("state") != "ready" or market.get("step") != -1:
        raise ValueError("A fresh launch requires the analysis phase")
    if (
        market.get("profile") != MARKET["profile"]
        or market.get("mark_type") != "mid"
        or market["rules"].get("settlement") != "mid"
        or market.get("total_steps") != BARS
        or market.get("seconds_per_step") != MARKET["seconds"]
        or market.get("qualifier", {}).get("next_bar") != first
    ):
        raise ValueError("Plan and market clock/profile differ")
    for k in ("position_limit", "max_clip", "max_actions_per_sec", "gross_cap"):
        if market["rules"].get(k) != MARKET[k]:
            raise ValueError(f"Changed limit {k}")
    if not account.get("bot") or account["bot"].get("active") is False:
        raise ValueError("Expected an active dedicated bot")
    if (
        account["position"]
        or account["bot"]["position"]
        or account["open_orders"]
        or account.get("stop")
        or account.get("take_profit")
        or account.get("risk_locked")
        or account.get("risk", {}).get("risk_locked")
    ):
        raise ValueError("Account already in use")


class Writer:
    def __init__(self, client, log, enabled, rules, account, clock=time.monotonic):
        self.clock = clock
        self.client = client
        self.log = log
        self.enabled = enabled
        self.rules = rules
        self.pacer = Pacer(rules)
        self.position = account["position"]
        self.state = "READY"
        self.retry_at = 0.0
        self.account = account
        self.checked = self.clock()
        self.pending = None

    def transition(self, state, reason):
        if self.state in ("HALTED", "FINISHED"):
            return
        if state != self.state:
            self.log(dict(kind="state", state=state, reason=reason, position=self.position))
            self.state = state

    def refresh(self):
        account = self.client.account()
        self.checked = self.clock()
        self.account = account
        if (
            not account.get("bot")
            or account["position"] != account["bot"]["position"]
            or account.get("open_orders")
            or account.get("stop")
            or account.get("take_profit")
            or account["bot"].get("active") is False
            or account.get("risk_locked")
            or account.get("risk", {}).get("risk_locked")
        ):
            self.transition("HALTED", "external position, open order or risk lock")
            return False
        if self.pending is not None:
            if account["position"] != self.pending["expected"]:
                self.transition("RECONCILING", "unconfirmed fill")
                return False
            self.log(
                dict(
                    kind="reconciled",
                    intent=self.pending,
                    position=account["position"],
                    last_fill=(account.get("history") or [None])[0],
                )
            )
            self.position = account["position"]
            self.pending = None
        if account["position"] != self.position:
            self.transition("HALTED", "position drift")
            return False
        return True

    def route(self, msg, target, fresh):
        if (
            self.state in ("FINISHED", "HALTED", "PAUSED")
            or msg.get("recovered")
            or msg.get("finished")
        ):
            return
        if msg.get("state") != "running" or not fresh() or self.clock() < self.retry_at:
            return
        if (self.pending or self.clock() - self.checked > 2) and not self.refresh():
            return
        self.transition("RUNNING", "fresh tick")
        if not self.enabled or self.position == target:
            return
        while self.position != target:
            if not self.refresh() or not fresh():
                return
            bounded = limited_target(
                self.position, target, self.account["equity"], msg["mid"], self.rules
            )
            delta = clip_order(self.position, bounded, self.rules)
            side = "buy" if delta > 0 else "sell"
            room = self.account["risk"].get("room_" + side)
            if (
                delta == 0
                or room is None
                or abs(delta) > room
                or not self.pacer.allow(self.clock())
            ):
                self.log(dict(kind="veto", step=msg["step"], reason="risk or action limit"))
                return
            key = uuid.uuid4().hex
            intent = dict(
                kind="intent",
                step=msg["step"],
                side=side,
                qty=abs(delta),
                expected=self.position + delta,
                request_id=key,
            )
            self.log(intent)
            if not fresh():
                self.log(dict(kind="veto", request_id=key, reason="expired"))
                return
            start = time.monotonic()
            try:
                result = self.client.order(side, abs(delta), request_id=key)
            except (official.Rejected, official.RateLimited) as exc:
                self.retry_at = self.clock() + (exc.retry_after or 0)
                self.log(
                    dict(
                        kind="refusal",
                        step=msg["step"],
                        status=exc.status,
                        request_id=key,
                    )
                )
                self.refresh()
                return
            except official.APIError as exc:
                if exc.status in (401, 403, 409):
                    self.transition("HALTED", "authentication or conflicting request")
                    return
                self.pending = intent
                self.transition("RECONCILING", "unknown outcome")
                self.refresh()
                return
            self.log(
                dict(
                    kind="fill",
                    step=msg["step"],
                    request_id=key,
                    response=result,
                    rtt_ms=1000 * (time.monotonic() - start),
                )
            )
            self.position += result["filled"] * (1 if delta > 0 else -1)
            if result["filled"] != abs(delta) or result["resting"]:
                self.transition("HALTED", "unexpected execution")
                return

    def flatten(self, step):
        """An explicit FLATTEN file is consumed once. Leave the session paused."""
        if not self.enabled or self.state in ("FINISHED", "HALTED") or not self.refresh():
            return
        if not self.pacer.allow(self.clock(), emergency=True):
            self.transition("HALTED", "emergency action rate limited")
            return
        self.transition("PAUSED", "operator flatten")
        self.log(dict(kind="flatten_requested", step=step))
        try:
            result = self.client.close_position()
        except official.APIError:
            self.transition("HALTED", "verify close outcome manually")
            return
        self.log(dict(kind="flatten_result", step=step, response=result))
        self.position = result["position"]
        if not self.refresh() or self.position:
            self.transition("HALTED", "remaining exposure after close")


def session(client, history, plan, folder, enabled):
    first = next_bar(stamp(history.bars.index[-1]))
    state = warm(history, len(history.bars))
    team = client.request("GET", "/team")
    market = client.market()
    initial_clock_error = time.time() - market["ts"]
    account = client.account()
    preflight(team, market, account, plan["challenge"], first)
    rules = {**MARKET, **market["rules"]}
    pending = grouped(history.news).get(first, [])

    def log(row):
        append(folder / "events.jsonl", dict(row, time=time.time()))

    writer = Writer(client, log, enabled, rules, account)
    stream = queue.Queue(maxsize=256)
    last = {
        "step": -1,
        "connected": False,
        "state": "ready",
        "arrival": time.monotonic(),
    }
    stop = threading.Event()

    def reconnect(_):
        last["connected"] = False
        client.feed_account = None

    def receive():
        try:
            for msg in client.stream(until_done=True, on_reconnect=reconnect):
                if stop.is_set():
                    return
                last["arrival"] = time.monotonic()
                last["connected"] = client.feed_account is not None
                if msg.get("state"):
                    last["state"] = msg["state"]
                if msg["type"] == "tick":
                    last["step"] = msg["step"]
                stream.put((msg, time.monotonic()), timeout=1)
        finally:
            last["connected"] = False
            stop.set()

    thread = threading.Thread(target=receive, daemon=True)
    thread.start()
    print("Session journal", folder, flush=True)
    engine, round_id = None, None
    try:
        while not stop.is_set() or not stream.empty():
            try:
                msg, arrival = stream.get(timeout=1)
            except queue.Empty:
                if last["state"] == "running" and time.monotonic() - last["arrival"] > 2:
                    writer.transition("RECONCILING", "feed stalled")
                    last["connected"] = False
                    writer.checked = 0
                continue
            kind = msg["type"]
            log(
                dict(
                    kind="feed",
                    message={k: v for k, v in msg.items() if k != "leaderboard"},
                )
            )
            if kind == "finished":
                writer.transition("FINISHED", "session ended")
                break
            if kind == "status":
                writer.transition(
                    "PAUSED" if msg["state"] == "paused" else "READY", "market status"
                )
                continue
            if kind == "hello":
                writer.checked = 0
                continue
            if kind == "snapshot":
                if msg["state"] == "finished":
                    writer.transition("FINISHED", "snapshot")
                    break
                if msg["step"] != -1:
                    if (
                        engine is None
                        or round_id != msg["round"]
                        or msg["step"] < engine.step
                        or len(msg.get("history", [])) <= msg["step"]
                        or len(msg.get("volumes", [])) <= msg["step"]
                    ):
                        writer.transition("HALTED", "incomplete snapshot")
                        break
                    history_news = {}
                    for event in client.news():
                        history_news.setdefault(event["tradable_from_bar"], []).append(event)
                    for recovered_step in range(engine.step + 1, msg["step"] + 1):
                        following = next_bar(engine.expected)
                        recovered = dict(
                            type="tick",
                            round=round_id,
                            step=recovered_step,
                            recovered=True,
                            mid=msg["history"][recovered_step],
                            volume=msg["volumes"][recovered_step],
                            news=history_news.get(following, []),
                        )
                        log(dict(kind="feed", message=recovered))
                        engine.tick(recovered)
                    writer.checked = 0
                    continue
                if engine is not None and (engine.step >= 0 or msg["round"] != round_id):
                    writer.transition("HALTED", "unexpected round reset")
                    break
                round_id = msg["round"]
                initial = merge_news(
                    pending,
                    [e for e in msg.get("news", []) if e.get("tradable_from_bar") == first],
                )
                if engine is None:
                    engine = StreamEngine(state, plan["model"], [plan["rule"]], first, initial)
                writer.checked = 0
                continue
            if kind != "tick":
                continue
            if engine is None or msg["round"] != round_id:
                writer.transition("HALTED", "missing snapshot or different round")
                break
            decision = engine.tick(msg)
            if msg.get("finished") or msg["step"] == BARS - 1:
                writer.transition("FINISHED", "last tick")
                break
            if not decision or msg.get("recovered"):
                continue
            step = msg["step"]
            target = decision[plan["rule"]]

            def fresh(step=step, msg=msg, arrival=arrival, *, emergency=False):
                return (
                    last["connected"]
                    and last["step"] == step
                    and last["state"] == "running"
                    and msg.get("qualifier", {}).get("next_bar")
                    and (emergency or not (folder / "PAUSE").exists())
                    and time.monotonic() - arrival < 0.45
                    and abs(time.time() - msg["ts"] - initial_clock_error) < 0.5
                )

            if enabled and (folder / "FLATTEN").exists():
                if fresh(emergency=True):
                    (folder / "PAUSE").touch()
                    writer.flatten(step)
                    if writer.state == "HALTED":
                        break
                    if writer.state == "PAUSED" and writer.position == 0:
                        (folder / "FLATTEN").rename(folder / f"flatten-{step}.requested")
                continue

            if (
                writer.state == "PAUSED"
                and last["state"] == "running"
                and not (folder / "PAUSE").exists()
            ):
                writer.transition("READY", "resumed")
            writer.route(msg, target, fresh)
            check = dict(
                kind="decision",
                step=step,
                bar=engine.expected,
                target=target,
                position=writer.position,
                state=writer.state,
                equity=writer.account["equity"],
                plan=plan["id"],
                trades=writer.account.get("completed_trades"),
                room=writer.account.get("risk"),
                age_ms=(time.monotonic() - arrival) * 1000,
            )
            log(check)
            if step % 12 == 0:
                write(folder / "checkpoint.json", check)
                print(check, flush=True)
            if step == 1500 and (check["trades"] or 0) < 8:
                print("Activity alert: below eight completed trades", flush=True)
            if writer.state == "HALTED":
                break
        if writer.state == "FINISHED":
            end = client.account()
            write(
                folder / "result.json",
                dict(
                    equity=end["equity"],
                    position=end["position"],
                    trades=end.get("completed_trades"),
                    fills=end.get("trades"),
                    result=next(
                        (
                            c.get("result")
                            for c in client.request("GET", "/team")["challenges"]
                            if c["id"] == plan["challenge"]
                        ),
                        None,
                    ),
                ),
            )
        else:
            raise RuntimeError("Session stopped. Check confirmed account exposure.")
    finally:
        stop.set()


def online(history, folder, enabled):
    plan = read(folder / "plan.json")
    if enabled and not readiness(folder)["offline_gates_passed"]:
        raise ValueError("No executable verified plan")
    if not history.audit["client_matches"]:
        raise ValueError("Review new client before connecting")
    with sender_lock(), official.Client(URL, os.environ["MQ_KEY"], retries=0, timeout=2) as client:
        # CLI loads a read-only input copy. The verified run owns the session path.
        target = folder.parent.parent / "sessions" / uuid.uuid4().hex
        target.mkdir(parents=True)
        write(target / "plan.json", plan)
        session(client, history, plan, target, enabled)
