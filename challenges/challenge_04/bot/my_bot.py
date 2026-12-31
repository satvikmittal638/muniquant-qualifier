"""Challenge 4 template adapter. Local dry rehearsal is separate from explicit live use."""

import argparse
import getpass
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd

from challenges.challenge_03.bot.live import TickWriter, time_offset
from harness.bot import URL, preflight, sender_lock
from harness.client import official
from harness.clock import grouped, merge_news, next_bar
from harness.common import MARKET, append, digest, read, write

from .policy import RULE, Policy, prior_warning
from .research import OUT, P
from .verify import LOCK, identity

USE_EXAMPLES = False
FIRST = "2026-12-21 08:00"
MAX_AGE = 0.40


def version():
    from harness.common import release

    files = [
        Path(__file__),
        Path(__file__).with_name("rehearse.py"),
        Path(__file__).resolve().parents[3] / "challenges/challenge_03/bot/live.py",
        P / "news.csv",
        P / "prices_hourly.csv",
        LOCK,
        OUT / "holdout.json",
    ]
    return digest([identity(), release(), *[digest(p.read_bytes()) for p in files]])


def validate():
    decision = read(LOCK)
    proof = read(OUT / "holdout.json")
    if not proof["passed"] or not all(
        row["rule"] == RULE and row["code"] == identity() for row in (decision, proof)
    ):
        raise RuntimeError("Policy or validation mismatch")


def seed():
    n = pd.read_csv(P / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
    last = pd.read_csv(P / "prices_hourly.csv").timestamp.iat[-1]
    if next_bar(last) != FIRST:
        raise ValueError("Unexpected history end")
    recent = n[n.tradable_from_bar.dt.date == pd.Timestamp(last).date()]
    return grouped(n[n.tradable_from_bar == pd.Timestamp(FIRST)]).get(FIRST, []), prior_warning(
        recent.to_dict("records")
    )


class TimedWriter(TickWriter):
    def refresh(self):
        start = time.monotonic()
        ok = super().refresh()
        self.log(dict(kind="account_check", ok=ok, elapsed_ms=1000 * (time.monotonic() - start)))
        return ok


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

    for msg in c.stream(until_done=True, give_up_after=60):
        start = time.monotonic()
        kind = msg.get("type")
        if kind == "snapshot":
            if policy or msg.get("step") != -1 or msg.get("state") != "ready":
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enable-orders", action="store_true")
    ap.add_argument(
        "--challenge",
        required=True,
        help="Exact team challenge ID, verified against /team and opening date",
    )
    args = ap.parse_args()
    validate()
    proof = read(OUT / "mock.json")
    if not proof["passed"] or proof["version"] != version():
        raise RuntimeError("Repeat offline rehearsal")
    key = getpass.getpass("Dedicated bot key: ")
    if not key:
        raise ValueError("No key")
    with (
        sender_lock(),
        httpx.Client(
            base_url=URL, timeout=5, limits=httpx.Limits(keepalive_expiry=20)
        ) as transport,
    ):
        c = official.Client(URL, key, http=transport, retries=0)
        team = c.request("GET", "/team")
        a = c.account()
        preflight(team, c.market(), a, args.challenge, FIRST)
        if team.get("phase") != "analysis" or a.get("trades"):
            raise RuntimeError("Not a fresh challenge")
        folder = OUT.parent / "sessions" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        folder.mkdir(parents=True, exist_ok=False)
        print("Journal", folder, "orders enabled", args.enable_orders, flush=True)

        def log(event):
            append(folder / "events.jsonl", dict(event, wall=time.time()))
            if event["kind"] in (
                "intent",
                "fill",
                "refusal",
                "state",
                "skipped",
                "veto",
                "reconciled",
            ):
                print(
                    event["kind"],
                    event.get("step", ""),
                    event.get("side", ""),
                    event.get("qty", ""),
                    event.get("reason", ""),
                    flush=True,
                )

        run(c, FIRST, *seed(), a, args.enable_orders, log, offset=time_offset(c), controls=folder)
        team = c.request("GET", "/team")
        result = next(
            (ch.get("result") for ch in team.get("challenges", []) if ch["id"] == args.challenge),
            None,
        )
        write(folder / "result.json", dict(result=result))


if __name__ == "__main__":
    main()
