"""Explicitly armed live / observer launcher for the Challenge 2 v4 bot.

Safety design:
- Reuses `harness.bot.preflight`, `harness.bot.Writer`, `harness.bot.sender_lock`,
  and the reviewed `harness.client.official.Client`.
- NEVER accesses `MQ_KEY` or the network in `--mode offline-verify` (the default).
- Refuses live orders unless `--mode live --i-understand-live` is passed AND all
  5 offline verification gates match the current bundle & code sha256 hashes.
- Operator kill switches: create `PAUSE` or `FLATTEN` inside the session folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import queue
import sys
import threading
import time
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from challenges.challenge_02.bot.features_live import LiveBotEngine
from harness.bot import URL, Writer, preflight, sender_lock
from harness.client import official
from harness.clock import grouped, merge_news, next_bar, stamp
from harness.common import MARKET, append, write

DEFAULT_DATA = ROOT / "challenges/challenge_02"
DEFAULT_ART = ROOT / "challenges/challenge_02/bot/artifacts"
SESSIONS = ROOT / "challenges/challenge_02/bot/sessions"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_artifact_binding(art_dir: Path) -> tuple[dict, dict, dict]:
    manifest = json.loads((art_dir / "manifest.json").read_text())
    verif = json.loads((art_dir / "verification.json").read_text())
    bundle_path = art_dir / "model_bundle.pkl"
    if _sha256(bundle_path) != manifest["bundle_sha256"]:
        raise RuntimeError("model_bundle.pkl hash mismatch vs manifest.json")
    if _sha256(ROOT / "challenges/challenge_02/bot/features_live.py") != manifest["features_sha256"]:
        raise RuntimeError("features_live.py changed since verification — re-run train_and_verify.py")
    if _sha256(ROOT / "challenges/challenge_02/bot/run_bot.py") != manifest["run_bot_sha256"]:
        raise RuntimeError("run_bot.py changed since verification — re-run train_and_verify.py")
    if not verif.get("all_passed") or verif.get("bundle_sha256") != manifest["bundle_sha256"]:
        raise RuntimeError("Offline 5-gate verification has not passed for this bundle")
    with bundle_path.open("rb") as f:
        bundle = pickle.load(f)
    return bundle, manifest, verif


def run_online(data_dir: Path, art_dir: Path, challenge: str, lots: int, enabled: bool) -> None:
    bundle, manifest, verif = verify_artifact_binding(art_dir)
    if not (1 <= lots <= 5):
        raise ValueError("Choose --lots between 1 and 5 (default 1 maximizes official Q-Score)")

    bars = pd.read_csv(data_dir / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).set_index("timestamp")
    news_df = pd.read_csv(data_dir / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
    first = next_bar(stamp(bars.index[-1]))
    pending = grouped(news_df).get(first, [])
    hist_news = news_df[news_df["tradable_from_bar"] < pd.Timestamp(first)]

    folder = SESSIONS / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "launch.json", dict(
        challenge=challenge, lots=lots, enabled=enabled,
        bundle_sha256=manifest["bundle_sha256"],
        started_at=time.time(),
    ))

    def log(row):
        append(folder / "events.jsonl", dict(row, time=time.time()))

    with sender_lock():
        # Credential read happens ONLY here after all offline checks pass!
        api_key = os.environ["MQ_KEY"]
        with official.Client(URL, api_key, retries=0, timeout=2) as client:
            team = client.request("GET", "/team")
            market = client.market()
            account = client.account()
            preflight(team, market, account, challenge, first)
            rules = {**MARKET, **market["rules"]}
            writer = Writer(client, log, enabled, rules, account)

            stream: queue.Queue = queue.Queue(maxsize=256)
            last = {"step": -1, "connected": False, "state": "ready", "arrival": time.monotonic()}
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

            threading.Thread(target=receive, daemon=True).start()
            print(f"[chall2_bot] mode={'LIVE' if enabled else 'OBSERVER'} lots={lots} session={folder}", flush=True)
            engine, round_id = None, None
            initial_clock_error = time.time() - market["ts"]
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
                    log(dict(kind="feed", message={k: v for k, v in msg.items() if k != "leaderboard"}))
                    if kind == "finished":
                        writer.transition("FINISHED", "session ended")
                        break
                    if kind == "status":
                        writer.transition("PAUSED" if msg["state"] == "paused" else "READY", "market status")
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
                            hnews = {}
                            for ev in client.news():
                                hnews.setdefault(ev["tradable_from_bar"], []).append(ev)
                            for rec_step in range(engine.step + 1, msg["step"] + 1):
                                fol = next_bar(engine.expected)
                                engine.tick(dict(
                                    step=rec_step, recovered=True,
                                    mid=msg["history"][rec_step],
                                    volume=msg["volumes"][rec_step],
                                    news=hnews.get(fol, []),
                                ))
                            writer.checked = 0
                            continue
                        round_id = msg["round"]
                        initial = merge_news(
                            pending,
                            [e for e in msg.get("news", []) if e.get("tradable_from_bar") == first],
                        )
                        if engine is None:
                            engine = LiveBotEngine(bars, hist_news, bundle, first, initial, lots=lots)
                        writer.checked = 0
                        continue
                    if kind != "tick":
                        continue
                    if engine is None or msg["round"] != round_id:
                        writer.transition("HALTED", "missing snapshot or round mismatch")
                        break
                    target = engine.tick(msg)
                    if msg.get("finished"):
                        writer.transition("FINISHED", "last tick")
                        break
                    if target is None or msg.get("recovered"):
                        continue
                    step = msg["step"]
                    if enabled and (folder / "FLATTEN").exists():
                        (folder / "FLATTEN").rename(folder / f"flatten-{step}.requested")
                        (folder / "PAUSE").touch()
                        writer.flatten(step)
                        continue

                    def fresh():
                        return (
                            last["connected"]
                            and last["step"] == step
                            and last["state"] == "running"
                            and msg.get("qualifier", {}).get("next_bar")
                            and not (folder / "PAUSE").exists()
                            and time.monotonic() - arrival < 0.45
                            and abs(time.time() - msg["ts"] - initial_clock_error) < 0.5
                        )

                    if writer.state == "PAUSED" and last["state"] == "running" and not (folder / "PAUSE").exists():
                        writer.transition("READY", "resumed")
                    writer.route(msg, target, fresh)
                    check = dict(
                        kind="decision", step=step, bar=engine.expected,
                        score=round(engine.last_score, 4), target=target,
                        position=writer.position, state=writer.state,
                        equity=writer.account["equity"],
                        trades=writer.account.get("completed_trades"),
                        age_ms=round((time.monotonic() - arrival) * 1000.0, 1),
                    )
                    log(check)
                    if step % 12 == 0:
                        write(folder / "checkpoint.json", check)
                        print(check, flush=True)
                    if step == 1500 and (check["trades"] or 0) < 10:
                        print("ALERT: fewer than 10 completed trades at step 1500!", flush=True)
                    if writer.state == "HALTED":
                        break
                if writer.state == "FINISHED":
                    end = client.account()
                    write(folder / "result.json", dict(
                        equity=end["equity"], position=end["position"],
                        trades=end.get("completed_trades"), fills=end.get("trades"),
                    ))
                    print(f"[chall2_bot] FINISHED equity={end['equity']} trades={end.get('completed_trades')}", flush=True)
                else:
                    raise RuntimeError("Session halted before finish — check account exposure immediately.")
            finally:
                stop.set()


def main():
    p = argparse.ArgumentParser(description="MuniQuant Challenge 2 live-safe v4 bot")
    p.add_argument("--mode", choices=["offline-verify", "observer", "live"], default="offline-verify")
    p.add_argument("--challenge", default="2026-12-21", help="Active qualifier challenge ID from /team")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--artifacts", type=Path, default=DEFAULT_ART)
    p.add_argument("--lots", type=int, default=1, help="Fixed trade size in lots (1..5; default 1 maximizes Q-Score)")
    p.add_argument("--i-understand-live", action="store_true", help="Required explicit arm flag for --mode live")
    args = p.parse_args()

    if args.mode == "offline-verify":
        _, manifest, verif = verify_artifact_binding(args.artifacts)
        print(json.dumps(dict(manifest=manifest, verification=verif), indent=2))
        return
    if args.mode == "live" and not args.i_understand_live:
        raise SystemExit("Refusing live orders without --i-understand-live")
    run_online(args.data_dir, args.artifacts, args.challenge, args.lots, enabled=(args.mode == "live"))


if __name__ == "__main__":
    main()
