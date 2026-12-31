"""One user-authorized simulated qualifier, foreground worker with a detached launcher."""

import os
import subprocess
import sys
import time

from harness.common import read

from .extensions.priority import NAME
from .my_bot import HERE, launch, validate


def main():
    validate(NAME)
    tests = read(HERE / "followup/results/stability.json")
    if tests["minimum_sr"] <= 0 or tests["minimum_completed"] < 8:
        raise RuntimeError("Stability checks missing")
    if sys.argv[1:] == ["--worker"]:
        launch(NAME, True, dedicated="Dec18-News", expected="2026-12-20", display_name="cur_trader")
        return
    if sys.argv[1:] != ["--start-challenge5"]:
        raise SystemExit("Explicit launch required")
    (HERE / "sessions").mkdir(exist_ok=True, mode=0o700)
    path = HERE / "sessions" / time.strftime("worker-%Y%m%d-%H%M%S.log")
    os.umask(0o077)
    with path.open("x") as output:
        worker = subprocess.Popen(
            [
                "/usr/bin/caffeinate",
                "-i",
                sys.executable,
                "-u",
                "-m",
                "challenges.challenge_05.lab.arm_once",
                "--worker",
            ],
            cwd=HERE.parents[2],
            stdout=output,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    print("One-round worker", worker.pid, path, flush=True)
    for _ in range(90):
        if worker.poll() is not None:
            raise SystemExit("Worker stopped. Inspect its log.")
        log = path.read_text()
        if "WebSocket authentication confirmed" in log and "connected, waiting" in log:
            print("Connected and authenticated.", flush=True)
            return
        time.sleep(0.5)
    print("Worker still starting. Inspect its log before any further action.")


if __name__ == "__main__":
    main()
