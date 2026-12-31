"""Group local round files without moving working code, inputs or event logs.

Run with --check for a read-only check. Existing files and mismatched links
are never replaced. The original Python projects still run from their own cwd.
"""

import argparse
import os
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "practice_chall"
PROJECTS = ROOT / "challenges"
PACKAGE = {
    "AI_BOT_GUIDE.md",
    "README.md",
    "prices_daily.csv",
    "prices_hourly.csv",
    "news.csv",
    "muniquant_client.py",
    "qualifier_bot_template.py",
}
BOT = {"my_bot.py", "my_bot_v2.py", "strategy.py", "run_session.py", "run_session_v2.py"}
SESSION = {
    "result.json",
    "official.json",
    "session_metrics.json",
    "session13.json",
    "settlement.txt",
    "reconciled.txt",
}
OPERATIONS = {
    "deploy.py",
    "deployment.py",
    "check_run.py",
    "collect.py",
    "fills.py",
    "monitor.py",
    "observe.py",
    "preflight.py",
    "reconcile_log.py",
    "reconcile15.py",
    "result.py",
    "session.py",
    "session_review15.py",
    "settlement.py",
    "verify_run.py",
    "verify_live.py",
    "watch_session.py",
    "fill_check.py",
}


def folder(path):
    name = path.name
    if "versions" in path.parts or path.suffix == ".patch":
        return "versions"
    if name in BOT:
        return "bot"
    if name.startswith("test_") and path.suffix == ".py":
        return "tests"
    if name in OPERATIONS:
        return "operations"
    if name.startswith(("backtest", "final_backtest", "replay")) and path.suffix == ".py":
        return "backtests"
    if path.suffix in {".py", ".sh"}:
        return "research"
    if path.suffix in {".png", ".svg", ".html", ".jpg"}:
        return "plots"
    if name in SESSION or (path.suffix == ".log" and name != "rebuild.log"):
        return "sessions"
    if path.suffix == ".csv":
        return "results/tables"
    if path.suffix in {".txt", ".log"}:
        return "results/text"
    if path.suffix in {".json", ".npy", ".npz"}:
        return "results/other"
    return None


def entries():
    for src in sorted(DOWNLOADS.iterdir()):
        match = re.fullmatch(r"muniquant_qualifier_history(?: ([0-9]+))?", src.name)
        if not match or not src.is_dir():
            continue
        num = int(match[1] or 1)
        out = PROJECTS / ("practice" if num == 1 else f"{num:02d}")
        missing = [f for f in PACKAGE if not (src / f).is_file()]
        if missing:
            raise ValueError(f"Incomplete download {src.name}, missing {missing}")
        yield out / "history", src
        if num <= 5:
            continue  # Older package-based projects already have their own layout.
        for item in sorted(src.rglob("*")):
            rel = item.relative_to(src)
            if (
                any(part.startswith(".") or part == "__pycache__" for part in rel.parts)
                or item.is_symlink()
                or not item.is_file()
                or str(rel) in PACKAGE
            ):
                continue
            kind = folder(rel)
            if not kind:
                continue  # Documents are linked in place to preserve relative links.
            sub = list(rel.parts[:-1])
            if sub and sub[0] in {"research", "research6", "versions"}:
                sub.pop(0)
            yield out.joinpath(kind, *sub, item.name), item


def check_navigation():
    """Check the local links in our navigation pages and all project symlinks."""
    pages = [ROOT / "README.md"]
    pages.extend(ROOT / d / "README.md" for d in ("challenges", "reference", "rounds", "archive"))
    pages.extend(PROJECTS.glob("*/README.md"))
    for page in pages:
        for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            if "://" not in link and not (page.parent / unquote(link.split("#")[0])).exists():
                yield f"Broken reference in {page.relative_to(ROOT)}: {link}"
    for directory, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in {".git", ".venv", "__pycache__"}]
        for name in dirs + files:
            p = Path(directory) / name
            if p.is_symlink() and not p.exists():
                yield f"Broken link {p.relative_to(ROOT)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report missing links without writing")
    args = parser.parse_args()
    planned = list(entries())
    conflicts = []
    pending = []
    destinations = set()
    for name, target in planned:
        if name in destinations:
            conflicts.append(f"Duplicate destination {name}")
        destinations.add(name)
        if name.parent.resolve() != name.parent:
            conflicts.append(f"Linked parent {name.parent}")
        elif name.is_symlink() and name.resolve() == target.resolve():
            continue
        elif name.exists() or name.is_symlink():
            conflicts.append(f"Occupied {name}")
        else:
            pending.append((name, target))
    if args.check:
        conflicts.extend(f"Missing {p}" for p, _ in pending)
        conflicts.extend(check_navigation())
    if conflicts:
        raise SystemExit("\n".join(conflicts))
    for name, target in pending:
        name.parent.mkdir(exist_ok=True, parents=True)
        name.symlink_to(os.path.relpath(target, name.parent), target_is_directory=target.is_dir())
    counts = Counter(p.relative_to(PROJECTS).parts[0] for p, _ in planned)
    print(f"{len(counts)} rounds, {len(planned)} indexed paths, {len(pending)} created")


if __name__ == "__main__":
    main()
