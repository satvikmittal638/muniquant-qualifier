"""Build the round directory from each guide, or verify it with --check."""

import argparse
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
ROUNDS = ROOT / "challenges"
INDEX = ROUNDS / "README.md"
# Later rounds use colocated scripts. Early rounds share the Python harness.
EARLY = {
    1: "../harness/strategy.py",
    2: "bot/run_bot.py",
    3: "bot/live.py",
    4: "lab/live.py",
    5: "lab/my_bot.py",
}


def render():
    rows = [
        "# Challenges",
        "",
        "[Repository overview](../README.md) · [Offline setup and data](../docs/replay.md)",
        "",
        "Each folder contains its strategy guide and the code for one market. "
        "Challenge 01 is practice. Keep each round’s three local CSVs beside its README.",
        "",
        "| Round | Strategy | Entry point |",
        "|---|---|---|",
    ]
    for number in range(1, 16):
        folder = ROUNDS / f"challenge_{number:02d}"
        guide = folder / "README.md"
        title = next(line for line in guide.read_text().splitlines() if line.startswith("# "))
        strategy = title.split(" · ", 1)[1]
        runner = EARLY.get(number, "my_bot.py")
        path = runner if number == 1 else f"{folder.name}/{runner}"
        rows.append(
            f"| [{number:02d}]({folder.name}/README.md) | {strategy} | [{runner.removeprefix('../')}]({path}) |"
        )
    return "\n".join(rows) + "\n"


def check():
    for folder in ROUNDS.glob("challenge_*"):
        if folder.is_symlink() or not re.fullmatch(r"challenge_(0[1-9]|1[0-5])", folder.name):
            raise SystemExit(f"Unexpected round directory {folder.name}")
        for name in ("muniquant_client.py", "qualifier_bot_template.py"):
            if not (folder / name).is_file():
                raise SystemExit(f"Missing {name} in {folder.name}")
    for doc in [ROOT / "README.md", ROOT / "docs/replay.md", *ROUNDS.rglob("*.md")]:
        for href in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            if href.startswith(("https://", "http://", "#")):
                continue
            target = (doc.parent / unquote(href.split("#")[0])).resolve()
            if not target.is_relative_to(ROOT) or not target.exists():
                raise SystemExit(f"Broken link in {doc.relative_to(ROOT)} to {href}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without writing")
    args = parser.parse_args()
    content = render()
    if args.check:
        if not INDEX.exists() or INDEX.read_text() != content:
            raise SystemExit("Refresh the directory with python tools/index_challenges.py")
    else:
        INDEX.write_text(content)
    check()
    print("Verified 15 challenge guides and their local links.")


if __name__ == "__main__":
    main()
