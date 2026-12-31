"""One-shot C4 simulator worker. Only the named game and dedicated bot can pass preflight."""

import argparse
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from challenges.challenge_03.bot.access import retrieve
from challenges.challenge_03.bot.live import NAME, connection, ensure_free, time_offset
from challenges.challenge_04.bot.my_bot import FIRST, MAX_AGE, TimedWriter, seed
from challenges.challenge_04.bot.research import P
from harness.bot import URL, preflight, sender_lock
from harness.client import official
from harness.clock import merge_news
from harness.common import MARKET, ROOT, append, digest, read, release, write

from .policy import LIMIT, RULE, Policy

CHALLENGE = "2026-12-19"
LAB = Path(__file__).resolve().parent
PROOF = LAB / "results/live_rehearsal.json"


def version():
    paths = [
        Path(__file__),
        LAB / "policy.py",
        LAB / "replay.py",
        ROOT / "challenges/challenge_04/bot/policy.py",
        ROOT / "challenges/challenge_04/bot/my_bot.py",
        ROOT / "challenges/challenge_04/bot/rehearse.py",
        ROOT / "challenges/challenge_03/bot/live.py",
        ROOT / "challenges/challenge_03/bot/access.py",
        P / "prices_hourly.csv",
        P / "news.csv",
    ]
    return digest([release(), *[digest(path.read_bytes()) for path in paths]])


def validate():
    proof = read(PROOF)
    if proof["version"] != version() or proof["rule"] != RULE or LIMIT != 2:
        raise RuntimeError("Repeat lab rehearsal before enabling this release")
    report = proof["checks"]["Challenge 4"]
    if not (
        report["targets"] == 18360
        and report["clean"]["trades"] >= 8
        and report["clean"]["net"] > 0
        and report["fault"]["recovered"] == 6
        and report["observer"]["orders"] == 0
    ):
        raise RuntimeError("Failed rehearsal")


class GameClient(official.Client):
    """Log positive authentication separately from the unauthenticated ready snapshot."""

    _identity = None

    @property
    def feed_account(self):
        return self._identity

    @feed_account.setter
    def feed_account(self, value):
        self._identity = value
        if value:
            print("WebSocket authenticated", NAME, flush=True)

    def _websocket(self, path):
        self._identity = None
        return super()._websocket(path)


def run(
    c,
    first,
    pending,
    previous,
    account,
    enabled,
    log,
    offset=0.0,
    clock=time.monotonic,
    controls=None,
):
    """Group the whole opening batch before sizing. Rebuild on replayed messages only."""
    writer = TimedWriter(c, log, enabled, MARKET, account, clock=clock)
    policy = None
    round_id = None

    def control(name):
        return bool(controls and (controls / name).exists())

    for msg in c.stream(until_done=True, give_up_after=120):
        start = time.monotonic()
        kind = msg.get("type")
        if kind == "snapshot":
            if policy and (policy.step >= 0 or msg.get("round") != round_id):
                raise RuntimeError("Cannot safely resume from a new snapshot")
            if msg.get("step") != -1 or msg.get("state") != "ready":
                raise RuntimeError("Requires ready phase. Check exposure before any restart.")
            round_id = msg["round"]
            upcoming = (msg.get("qualifier") or {}).get("next_bar")
            if upcoming and upcoming != first:
                raise RuntimeError("Unexpected first bar")
            batch = merge_news(
                pending, [e for e in msg.get("news", []) if e.get("tradable_from_bar") == first]
            )
            policy = Policy(first, batch, previous)
            log(dict(kind="ready", first=first, previous=previous, news=batch, enabled=enabled))
            print("connected, waiting for the session ...", flush=True)
            continue
        if kind == "status":
            log(dict(kind="status", state=msg.get("state")))
            continue
        if kind == "finished":
            break
        if kind not in ("hello", "tick"):
            continue
        if policy is None or msg.get("round") != round_id:
            raise RuntimeError("Unexpected round")
        if kind == "hello":
            writer.checked = float("-inf")
            continue
        log(
            dict(
                kind="tick",
                message={
                    k: msg.get(k)
                    for k in ("step", "mid", "qualifier", "news", "ts", "recovered", "finished")
                },
            )
        )
        q = policy.tick(msg)
        if q is None:
            continue
        if abs(q) > LIMIT:
            raise RuntimeError("Outside strategy limit")
        if msg.get("recovered"):
            writer.checked = float("-inf")
            log(dict(kind="recovered", step=msg["step"], target=q))
            continue

        def fresh(msg=msg, start=start):
            return bool(
                c.feed_account
                and msg.get("state") == "running"
                and not msg.get("finished")
                and (msg.get("qualifier") or {}).get("next_bar")
                and (msg.get("mid") or 0) > 0
                and time.monotonic() - start < MAX_AGE
                and abs(time.time() - offset - (msg.get("ts") or 0)) < MAX_AGE
            )

        if not fresh():
            log(
                dict(
                    kind="skipped",
                    step=msg["step"],
                    target=q,
                    reason="stale, missing clock, paused or unauthenticated",
                )
            )
            continue
        try:
            if enabled and control("FLATTEN"):
                (controls / "PAUSE").touch()
                writer.flatten(msg["step"])
                if writer.state == "PAUSED" and writer.position == 0:
                    (controls / "FLATTEN").rename(controls / f"flattened-{msg['step']}")
            elif not control("PAUSE"):
                if writer.state == "PAUSED":
                    writer.transition("READY", "resumed")

                def permitted(fresh=fresh):
                    return fresh() and not control("PAUSE") and not control("FLATTEN")

                writer.route(msg, q, permitted)
        except (official.ServerUnavailable, official.RateLimited):
            writer.checked = float("-inf")
            log(dict(kind="account_unavailable", step=msg["step"]))
        log(
            dict(
                kind="decision",
                step=msg["step"],
                bar=policy.bar,
                target=q,
                held=writer.position,
                state=writer.state,
                age_ms=1000 * (time.time() - offset - msg["ts"]),
                fresh=fresh(),
            )
        )
        if writer.state == "HALTED":
            raise RuntimeError("Account needs manual review")
    if not policy or policy.step != 2039:
        raise RuntimeError("Incomplete session. Check team position.")
    log(dict(kind="end", step=policy.step))
    print("Session finished. Check the official team result.", flush=True)


def launch(enable):
    validate()
    pending, previous = seed()
    key = retrieve(NAME)
    if not key:
        raise RuntimeError("Missing dedicated bot key")
    with sender_lock(), connection(key) as tr:
        c = GameClient(URL, key, http=tr, retries=0)
        team = c.request("GET", "/team")
        account = c.account()
        preflight(team, c.market(), account, CHALLENGE, FIRST)
        if (
            team.get("phase") != "analysis"
            or account.get("trades")
            or account["bot"]["name"] != NAME
        ):
            raise RuntimeError("Wrong bot or game already in use")
        matches = [x for x in ensure_free(c, NAME) if x["name"] == NAME]
        if len(matches) != 1 or not matches[0]["active"]:
            raise RuntimeError("Inactive bot")
        offset = time_offset(c)
        folder = LAB / "sessions" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        folder.mkdir(parents=True, exist_ok=False)
        write(
            folder / "release.json",
            dict(
                pid=os.getpid(),
                rule=RULE,
                challenge=CHALLENGE,
                first=FIRST,
                bot=NAME,
                enabled=enable,
                limit=LIMIT,
                version=version(),
                live_at=team["live_at"],
            ),
        )
        print("Journal", folder, flush=True)
        print(
            "Confirmed",
            CHALLENGE,
            NAME,
            RULE,
            "orders enabled",
            enable,
            "start",
            datetime.fromtimestamp(team["live_at"]).astimezone(),
            flush=True,
        )

        def log(event):
            append(folder / "events.jsonl", dict(event, wall=time.time()))
            if event["kind"] in (
                "reconciled",
                "fill",
                "refusal",
                "state",
                "skipped",
                "veto",
                "recovered",
                "status",
                "account_unavailable",
            ):
                print(
                    event["kind"],
                    event.get("step", ""),
                    event.get("side", ""),
                    event.get("qty", ""),
                    event.get("state", ""),
                    event.get("reason", ""),
                    flush=True,
                )
            if event["kind"] == "tick" and event["message"]["step"] % 120 == 0:
                print("Step", event["message"]["step"], flush=True)

        run(c, FIRST, pending, previous, account, enable, log, offset=offset, controls=folder)
        for _ in range(8):
            time.sleep(1)
            team = c.request("GET", "/team")
            result = next(
                (
                    ch.get("result")
                    for ch in team.get("challenges", [])
                    if ch.get("id") == CHALLENGE
                ),
                None,
            )
            if result:
                break
        write(folder / "result.json", dict(result=result))
        print("Official settlement recorded", bool(result), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--enable-orders", action="store_true")
    args = ap.parse_args()
    try:
        launch(args.enable_orders)
    except official.APIError as exc:
        raise SystemExit(f"Simulator API error {exc.status} on {exc.path}") from None
