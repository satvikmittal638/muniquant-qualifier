"""Challenge 5 qualifier adapter. No network activity without an explicit mode."""

import argparse
import getpass
import time
from datetime import UTC, datetime

from challenges.challenge_03.bot.live import TickWriter, connection, ensure_free, time_offset
from harness.bot import URL, preflight, sender_lock
from harness.client import official
from harness.common import MARKET, append, digest, read, release, write

from .data import HERE, OUT, SRC
from .extensions import priority
from .latency import OpeningWriter
from .policy import LIMIT, Policy
from .validation import LOCK, decision

USE_EXAMPLES = False
FIRST = "2026-12-21 08:00"
MODES = ("pair_high", "inventory_only", priority.NAME)
PROOF = OUT / "stream_check.json"


class Feed(official.Client):
    _identity = None

    @property
    def feed_account(self):
        return self._identity

    @feed_account.setter
    def feed_account(self, value):
        self._identity = value
        if value:
            print("WebSocket authentication confirmed", flush=True)

    def _websocket(self, path):
        self.feed_account = None
        return super()._websocket(path)


def version():
    inputs = [
        HERE / "my_bot.py",
        HERE / "latency.py",
        HERE / "rehearse.py",
        HERE / "diagnostics.py",
        HERE / "extensions/priority.py",
        HERE / "extensions/search.py",
        HERE / "extensions/paths.py",
        HERE / "extensions/audit.py",
        HERE.parents[2] / "challenges/challenge_03/bot/live.py",
        SRC / "prices_hourly.csv",
        SRC / "news.csv",
        LOCK,
        OUT / "reserved.json",
    ]
    return digest([decision(), release(), *[digest(p.read_bytes()) for p in inputs]])


def validate(mode):
    proof = read(PROOF)
    if read(LOCK) != decision() or proof["version"] != version():
        raise RuntimeError("Re-run the offline rehearsal and check the model lock.")
    p = proof[mode]
    if (
        p["bars"] != 9 * 2040
        or p["clean"]["trades"] < 8
        or p["observer"]["orders"]
        or p["fault"]["recovered"] != 6
    ):
        raise RuntimeError("Missing execution checks.")


def target(policy, msg, mode):
    # Same calculation as the locked strategy after dropping the supply contribution.
    if mode == "inventory_only" and isinstance(msg.get("news"), list):
        items = msg["news"]
        if any(not isinstance(e, dict) for e in items):
            items = []
        msg = dict(msg, news=[e for e in items if e.get("category") != "SUPPLY_DISRUPTION"])
    return policy.tick(msg)


def run(
    c,
    first,
    account,
    enabled,
    log,
    mode,
    offset=0.0,
    clock=time.monotonic,
    controls=None,
    closes=None,
):
    if mode not in MODES:
        raise ValueError("Unknown strategy")
    writer_type = OpeningWriter if mode == priority.NAME else TickWriter
    writer = writer_type(c, log, enabled, MARKET, account, clock=clock)
    try:
        return _stream(c, first, writer, enabled, log, mode, offset, controls, closes)
    finally:
        if isinstance(writer, OpeningWriter):
            writer.close()


def _stream(c, first, writer, enabled, log, mode, offset, controls, closes):
    def invalidate():
        if isinstance(writer, OpeningWriter):
            writer.invalidate()
        else:
            writer.checked = float("-inf")

    limit = priority.LIMIT if mode == priority.NAME else LIMIT
    if mode == priority.NAME and closes is None:
        closes = priority.history()
    policy = None
    rid = None

    def paused():
        return controls is not None and (
            (controls / "PAUSE").exists() or (controls / "FLATTEN").exists()
        )

    for msg in c.stream(until_done=True, give_up_after=120):
        start = time.monotonic()
        kind = msg.get("type")
        if kind == "snapshot":
            if policy is not None and policy.step >= 0:
                raise RuntimeError("Unrecoverable stream reset. Check the position.")
            q = msg.get("qualifier") or {}
            if (
                msg.get("state") != "ready"
                or msg.get("step") != -1
                or not msg.get("round")
                or q.get("next_bar", first) != first
            ):
                raise RuntimeError("Expected a fresh qualifier analysis window.")
            rid = msg["round"]
            if mode == priority.NAME:
                initial = [
                    e
                    for e in (msg.get("news") or [])
                    if isinstance(e, dict) and e.get("tradable_from_bar") == first
                ]
                policy = priority.Priority(first, closes, initial)
            else:
                policy = Policy(first)
            log(dict(kind="ready", enabled=enabled, first=first, news=msg.get("news", [])))
            print("connected, waiting for the session ...", flush=True)
            continue
        if kind == "finished":
            break
        if kind not in ("tick", "hello"):
            continue
        if policy is None or msg.get("round") != rid:
            raise RuntimeError("Round changed. Check the position.")
        if kind == "hello":
            invalidate()
            continue
        log(
            dict(
                kind="tick",
                message={
                    k: msg.get(k)
                    for k in (
                        "step",
                        "mid",
                        "volume",
                        "qualifier",
                        "news",
                        "ts",
                        "recovered",
                        "finished",
                    )
                },
            )
        )
        want = target(policy, msg, mode)
        if want is None:
            continue
        if abs(want) > limit:
            raise RuntimeError("Position cap")
        if msg.get("recovered"):
            invalidate()
            log(dict(kind="recovered", step=msg["step"], target=want))
            continue

        def fresh(msg=msg, start=start):
            return bool(
                c.feed_account
                and msg.get("state") == "running"
                and not msg.get("finished")
                and (msg.get("qualifier") or {}).get("next_bar")
                and (msg.get("mid") or 0) > 0
                and time.monotonic() - start < 0.37
                and abs(time.time() - offset - (msg.get("ts") or 0)) < 0.37
            )

        if not fresh():
            invalidate()
            log(
                dict(
                    kind="skipped", step=msg["step"], target=want, reason="stale or unauthenticated"
                )
            )
            continue
        if paused():
            want = 0
        try:

            def permitted(want=want, fresh=fresh):
                return fresh() and (not want or not paused())

            writer.route(msg, want, permitted)
        except (official.ServerUnavailable, official.RateLimited):
            invalidate()
            log(dict(kind="account_unavailable", step=msg["step"]))
        log(
            dict(
                kind="decision",
                step=msg["step"],
                bar=policy.bar,
                target=want,
                held=writer.position,
                state=writer.state,
            )
        )
        if writer.state == "HALTED":
            raise RuntimeError("Writer halted. Verify account manually.")
    if policy is None or policy.step != 2039:
        raise RuntimeError("Incomplete session. Check account.")
    log(dict(kind="end", step=policy.step))


def match_history(http, challenge):
    # Folder suffixes are local download numbers, not authoritative server IDs.
    for file in ("prices_hourly.csv", "news.csv"):
        r = http.get("/data/history/" + file, params={"challenge": challenge}, timeout=60)
        if r.status_code != 200 or digest(r.content) != digest((SRC / file).read_bytes()):
            raise RuntimeError("The active qualifier history does not match this release.")


def launch(mode, enabled, *, dedicated=None, expected=None, display_name=None):
    validate(mode)
    if dedicated:
        from challenges.challenge_03.bot.access import retrieve

        key = retrieve(dedicated)
    else:
        key = getpass.getpass("Dedicated qualifier bot key: ").strip()
    if not key:
        raise RuntimeError("Missing key")
    with sender_lock(), connection(key) as http:
        c = Feed(URL, key, http=http, retries=0)
        team = c.request("GET", "/team")
        challenge = team.get("active")
        if expected and challenge != expected:
            raise RuntimeError("Active game changed")
        if not challenge or team.get("phase") != "analysis":
            raise RuntimeError("Needs an active analysis window")
        match_history(http, challenge)
        account = c.account()
        preflight(team, c.market(), account, challenge, FIRST)
        name = account["bot"]["name"]
        if dedicated and name != (display_name or dedicated):
            raise RuntimeError("Unexpected bot account")
        # Our own authenticated GETs mark this bot online for 15 seconds.
        # The sender lock and ensure_free guard local writers and other active bots.
        own = [x for x in ensure_free(c, name) if x.get("name") == name]
        if account.get("trades") or len(own) != 1 or not own[0].get("active"):
            raise RuntimeError("Use an active dedicated bot with no other controller.")
        offset = time_offset(c)
        folder = HERE / "sessions" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        folder.mkdir(parents=True, exist_ok=False)
        write(
            folder / "release.json",
            dict(
                version=version(),
                bot=name,
                mode=mode,
                enabled=enabled,
                challenge=challenge,
                live_at=team["live_at"],
            ),
        )
        print(
            "Bot",
            name,
            "challenge",
            challenge,
            "orders enabled",
            enabled,
            "journal",
            folder,
            flush=True,
        )

        def log(event):
            append(folder / "events.jsonl", dict(event, wall=time.time()))
            if event["kind"] in (
                "intent",
                "fill",
                "refusal",
                "skipped",
                "recovered",
                "state",
                "reconciled",
                "veto",
                "account_unavailable",
            ):
                print(
                    event["kind"],
                    event.get("step", ""),
                    event.get("side", ""),
                    event.get("qty", ""),
                    event.get("state", ""),
                    flush=True,
                )

        run(c, FIRST, account, enabled, log, mode, offset, controls=folder)
        for _ in range(8):
            time.sleep(1)
            state = c.request("GET", "/team")
            result = next(
                (x.get("result") for x in state.get("challenges", []) if x.get("id") == challenge),
                None,
            )
            if result:
                break
        write(folder / "result.json", dict(result=result))
        print("Official settlement recorded", bool(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", choices=MODES, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--observe", action="store_true")
    action.add_argument(
        "--enable-orders",
        action="store_true",
        help="Explicitly arm the selected experimental rule for this synthetic qualifier.",
    )
    args = parser.parse_args()
    print(
        "The locked rule failed double fees. Both follow-ups are retrospective. "
        f"Requested rule {args.rule}, maximum lots {priority.LIMIT if args.rule == priority.NAME else LIMIT}.",
        flush=True,
    )
    try:
        launch(args.rule, args.enable_orders)
    except official.APIError as exc:
        raise SystemExit(f"Qualifier API error {exc.status} on {exc.path}") from None
