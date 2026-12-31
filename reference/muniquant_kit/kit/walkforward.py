"""Honest test of the whole pipeline:  python -P walkforward.py <history folder> <work dir> [blocks=6] [parallel=2]
For each of the last `blocks` 170-day blocks: run research.py on the data BEFORE the block only, then replay the block
through the live bot code with that config (gates learn online). Prints the Sharpe per block."""
import sys, os, re, subprocess, contextlib, io
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import research

src, work = Path(sys.argv[1]), Path(sys.argv[2]); K = int(sys.argv[3]) if len(sys.argv) > 3 else 6; PAR = int(sys.argv[4]) if len(sys.argv) > 4 else 2
h = pd.read_csv(src / "prices_hourly.csv"); n = pd.read_csv(src / "news.csv"); d = pd.read_csv(src / "prices_daily.csv")
nd = len(h) // 12; jobs = []
for a in range(K - 1, -1, -1):                       # a = blocks back from the end; a=0 is the last block
    end_day = nd - a * 170; start_day = end_day - 170
    for tag, upto in (("A", start_day), ("B", end_day)):
        f = work / f"blk{a}{tag}"; f.mkdir(parents=True, exist_ok=True)
        hh = h.iloc[: upto * 12]; hh.to_csv(f / "prices_hourly.csv", index=False); d.iloc[:upto].to_csv(f / "prices_daily.csv", index=False)
        lim = h.timestamp.iloc[upto * 12] if upto * 12 < len(h) else "9999"
        n[n.tradable_from_bar <= lim].to_csv(f / "news.csv", index=False)       # incl. overnight headlines for the next open
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cfg = research.main(str(work / f"blk{a}A"), str(work / f"cfg{a}.json"))
    rules = ", ".join(f"{r['name']}[{r['kind']}]" for r in cfg["day_rules"]) or "none"
    jobs.append((a, h.timestamp.iloc[start_day * 12][:10], rules, cfg["mr"]["on"]))
print(f"{len(jobs)} blocks prepared; replaying {PAR} at a time ...", flush=True)
res = {}
for i in range(0, len(jobs), PAR):
    procs = []
    for a, start, rules, mr in jobs[i:i + PAR]:
        env = dict(os.environ, MQ_STRATEGY="strategy_cfg", MQ_CONFIG=str(work / f"cfg{a}.json"))
        procs.append((a, subprocess.Popen([sys.executable, "-P", str(HERE / "bot.py"), "replay", str(work / f"blk{a}B"), "170"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
    for a, p in procs:
        out = p.communicate()[0]; m = re.search(r"SR ([-\d.]+) return ([-\d.]+)% completed (\d+)", out)
        res[a] = (float(m.group(1)), float(m.group(2)), int(m.group(3))) if m else (None, None, out[-300:])
for a, start, rules, mr in jobs:
    sr, ret, done = res[a]
    print(f"block starting {start}: SR {sr} return {ret}% completed {done} | MR {'on' if mr else 'off'} | rules: {rules}", flush=True)
ok = [v[0] for v in res.values() if v[0] is not None]
if ok: print(f"mean SR {sum(ok) / len(ok):.2f}, min {min(ok):.2f}, max {max(ok):.2f}")
