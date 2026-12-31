"""One command per challenge, AFTER the team has pressed Start on the trading screen:
    python -P go.py <bot key> [--launch] [--replay DAYS] [--url URL]
  1. finds the challenge the team is playing (never starts one),
  2. downloads its history into data/<challenge>/,
  3. runs research.py -> configs/<challenge>.json and prints the report,
  4. replays the last DAYS (default 40) of the history through the live bot code as a smoke test,
  5. with --launch: starts the bot detached (logs in logs/<challenge>/), trading that config."""
from __future__ import annotations
import sys, os, json, subprocess, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))


def main():
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    key = a[0]; url = a[a.index("--url") + 1] if "--url" in a else "https://qualifier.muniquant.org"
    days = int(a[a.index("--replay") + 1]) if "--replay" in a else 40
    from muniquant_client import Client
    with Client(url, key, timeout=10) as c:
        t = c.request("GET", "/team")
        cid = t.get("active")
        if not cid:
            print("No challenge is running. Open challenges:", [ch["id"] for ch in t.get("challenges", []) if ch.get("state") == "open"])
            sys.exit("Press Start on the trading screen first (one attempt per challenge), then run this again.")
        print(f"team {t.get('team')}: challenge {cid}, phase {t.get('phase')}, live in {t.get('live_in')} s")
        folder = HERE / "data" / str(cid)
        if not (folder / "news.csv").exists():
            c.download_history(str(folder)); print("history downloaded to", folder)
    import research
    cfg_path = HERE / "configs" / f"{cid}.json"; cfg_path.parent.mkdir(exist_ok=True)
    research.main(str(folder), str(cfg_path))
    env = dict(os.environ, MQ_STRATEGY="strategy_cfg", MQ_CONFIG=str(cfg_path))
    if days > 0:
        print(f"\n== smoke test: last {days} days through the live code"); sys.stdout.flush()
        subprocess.run([sys.executable, "-P", str(HERE / "bot.py"), "replay", str(folder), str(days)], env=env, check=True)
    if "--launch" in a:
        logdir = HERE / "logs" / str(cid); logdir.mkdir(parents=True, exist_ok=True)
        ps = (f"$env:MQ_STRATEGY='strategy_cfg'; $env:MQ_CONFIG='{cfg_path}'; "
              f"$p = Start-Process -FilePath '{sys.executable}' -ArgumentList @('-u','-P','\"{HERE / 'bot.py'}\"','{url}','{key}','\"{folder}\"','--tag','{cid}') "
              f"-WorkingDirectory '{HERE}' -RedirectStandardOutput '{logdir / 'stdout.log'}' -RedirectStandardError '{logdir / 'stderr.log'}' -WindowStyle Hidden -PassThru; $p.Id")
        pid = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout.strip()
        (logdir / "pid.txt").write_text(pid); time.sleep(8)
        print(f"\nbot started detached, pid {pid}; log {logdir / 'stdout.log'}"); print((logdir / "stdout.log").read_text()[-600:])
    else:
        print(f"\nconfig ready: {cfg_path}\nreview the report above, then launch with:  python -P go.py <bot key> --launch --replay 0")


if __name__ == "__main__":
    main()
