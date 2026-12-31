"""Reproducible command line workflow, with isolated online entry points."""

import argparse
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

from .common import (
    BARS,
    CONFIG,
    ROUNDS,
    digest,
    read,
    release,
    safe_id,
    versions,
    write,
)


def arguments():
    p = argparse.ArgumentParser(prog="mq", description=__doc__)
    commands = p.add_subparsers(required=True, dest="command")
    for name in (
        "doctor",
        "selftest",
        "scan",
        "analyse",
        "replay",
        "report",
        "mock-ws",
        "observe",
        "live",
        "reconcile",
    ):
        q = commands.add_parser(name)
        if name in ("doctor", "selftest"):
            q.add_argument("--offline", action="store_true")
        else:
            q.add_argument("--challenge", required=True, type=safe_id)
        if name in ("selftest", "scan", "analyse"):
            q.add_argument("--seed", type=int, default=42)
        if name in ("scan", "analyse"):
            q.add_argument("--input", required=True, type=Path)
            q.add_argument("--profile", choices=["sprint", "full"], default="sprint")
            q.add_argument("--budget-minutes", type=float)
            q.add_argument("--audit-only", action="store_true")
            q.add_argument("--resume", type=safe_id)
        if name in ("report", "replay", "mock-ws"):
            q.add_argument("--run", type=safe_id, default="latest")
        if name == "mock-ws":
            q.add_argument("--faults", choices=["all", "none"], default="all")
            q.add_argument("--seed", type=int, help="Require this frozen analysis seed")
        if name == "replay":
            q.add_argument("--verify", action="store_true")
        if name in ("live", "observe"):
            q.add_argument("--plan", type=Path, required=True)
        if name == "live":
            q.add_argument("--enable-orders", action="store_true", required=True)
        if name == "reconcile":
            q.add_argument("--session", type=safe_id, required=True)
    return p.parse_args()


def now():
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def resolve(challenge, run):
    paths = [
        p.parent
        for p in (ROUNDS / challenge).glob("*/runs/*/manifest.json")
        if read(p)["status"] == "complete" and (run == "latest" or p.parent.name == run)
    ]
    if run == "latest" and len({p.parent.parent for p in paths}) == 1:
        return max(paths, key=lambda p: p.name)
    if len(paths) != 1:
        raise ValueError("Specify a unique completed run ID")
    return paths[0]


def verify_plan(plan, history, challenge):
    if plan["id"] != digest({k: v for k, v in plan.items() if k != "id"}):
        raise ValueError("Corrupt plan")
    if (
        plan["code"] != release()
        or plan["challenge"] != challenge
        or plan["config"] != CONFIG
        or plan["data"] != history.audit["hashes"]
        or plan["dependencies"] != versions()
    ):
        raise ValueError("Challenge, code, configuration, dependencies or data differ. Reanalyse.")


def analyse(args):
    start = time.monotonic()
    from .data import load
    from .scan import scan
    from .validate import check_time, splits, validate

    history = load(args.input, args.challenge)
    folder = history.root / "runs" / (args.resume or now())
    print(folder, flush=True)
    identity = dict(
        challenge=args.challenge,
        profile=args.profile,
        seed=args.seed,
        release=release(),
        data=history.audit["hashes"],
        config=CONFIG,
        dependencies=versions(),
        python=platform.python_version(),
    )
    if args.resume:
        old = read(folder / "manifest.json")
        if old["status"] == "complete" or any(old[k] != v for k, v in identity.items()):
            raise ValueError("Resume requires an incomplete run and identical inputs")
    folder.mkdir(parents=True, exist_ok=bool(args.resume))
    manifest = dict(identity, status="running", timings={}, run=folder.name)
    write(folder / "manifest.json", manifest)
    write(folder / "audit.json", history.audit)
    deadline = start + args.budget_minutes * 60 if args.budget_minutes is not None else float("inf")
    times = manifest["timings"]

    def stage(name, fn):
        check_time(deadline)
        begin = time.monotonic()
        value = fn()
        times[name] = round(time.monotonic() - begin, 3)
        write(folder / "manifest.json", manifest)
        print(name, times[name], "s", flush=True)
        return value

    try:
        times["audit"] = round(time.monotonic() - start, 3)
        if args.audit_only:
            manifest["status"] = "audited"
            print(history.audit)
            return
        end = len(history.bars) - BARS
        if end < 720:
            raise ValueError("Insufficient development history after reserving 170 days")
        stage(
            "scan",
            lambda: scan(history, end, folder, args.seed, args.profile == "full"),
        )
        if args.command == "scan":
            manifest["status"] = "scanned"
            return
        splits(len(history.bars))
        plan = stage("walk_forward", lambda: validate(history, folder, manifest, deadline))
        from .replay import verify
        from .report import report

        stage("replay", lambda: verify(history, folder))
        certificate = ROUNDS / "selftest.json"
        if certificate.exists() and read(certificate)["code"] == manifest["release"]:
            write(folder / "selftest.json", read(certificate))
        from .replay import readiness

        readiness(folder)
        manifest["remaining"] = deadline - time.monotonic()
        write(folder / "manifest.json", manifest)
        stage("report", lambda: report(folder))
        check_time(deadline)
        manifest["status"] = "complete"
        print(plan["rule"], plan["reason"], folder / "report.html", flush=True)
    except BaseException as exc:
        manifest["status"] = "incomplete"
        manifest["error"] = type(exc).__name__
        raise
    finally:
        times["elapsed"] = round(time.monotonic() - start, 3)
        write(folder / "manifest.json", manifest)


def main():
    args = arguments()
    mode = args.command
    if mode == "doctor":
        from .common import PRACTICE
        from .data import load

        h = load(PRACTICE)
        print(
            "Python",
            platform.python_version(),
            versions(),
            "practice",
            h.audit["bars"],
            "bars",
        )
        print("Client matches", h.audit["client_matches"], "release", release())
        return
    if mode == "selftest":
        from .selftest import selftest

        outcome = selftest(args.seed)
        outcome.update(code=release(), seed=args.seed)
        write(ROUNDS / "selftest.json", outcome)
        print("Prefix checks passed. Synthetic retention", outcome["rates"])
        return
    if mode in ("scan", "analyse"):
        return analyse(args)
    from .data import load

    if mode == "reconcile":
        from .postmortem import reconcile

        sessions = list((ROUNDS / args.challenge).glob(f"*/sessions/{args.session}"))
        if len(sessions) != 1:
            raise ValueError("Expected exactly one session")
        folder = sessions[0]
        return print(reconcile(load(folder.parent.parent / "input"), folder))
    if mode in ("observe", "live"):
        folder = args.plan.resolve().parent
        if (
            folder.parent.name != "runs"
            or folder.parent.parent.parent != ROUNDS / args.challenge
            or args.plan.name != "plan.json"
        ):
            raise ValueError("Expected a frozen challenge plan")
        if read(folder / "manifest.json")["status"] != "complete":
            raise ValueError("Incomplete run")
    else:
        folder = resolve(args.challenge, args.run)
    print(folder, flush=True)
    if mode == "report":
        from .report import report

        return print("Report seconds", report(folder), folder / "report.html")
    plan = read(folder / "plan.json")
    if mode == "mock-ws" and args.seed is not None and args.seed != plan["seed"]:
        raise ValueError("Mock replay must use the frozen plan seed")
    history = load(folder.parent.parent / "input")
    verify_plan(plan, history, args.challenge)
    if mode == "replay":
        from .replay import verify

        return print(verify(history, folder))
    if mode == "mock-ws":
        from .mock_ws import rehearse
        from .replay import readiness
        from .report import report

        # A failed rerun must never leave the prior passing gate in place.
        for name in ["clean", "faults"] if args.faults == "all" else ["clean"]:
            write(folder / f"mock_{name}.json", dict(plan=plan["id"], parity=False))
        readiness(folder)
        print(rehearse(history, folder, False))
        if args.faults == "all":
            print(rehearse(history, folder, True))
        readiness(folder)
        report(folder)
        return
    from .bot import online

    online(history, folder, mode == "live")
