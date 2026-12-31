"""Append a recorded live session to its history (own use only; never share live data with other teams):
    python -P live_to_history.py <history folder> <logs/tag> <out folder>"""
import sys, json, pandas as pd
from pathlib import Path
hist, tag, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
h = pd.read_csv(hist / "prices_hourly.csv"); n = pd.read_csv(hist / "news.csv"); d = pd.read_csv(hist / "prices_daily.csv")
ticks = [json.loads(l) for l in open(tag / "ticks.jsonl", encoding="utf-8")]
last = float(h.close.iloc[-1]); rows = []; news = []; seen = set(zip(n.timestamp, n.category, n.sentiment)); steps = set()
days = pd.bdate_range(pd.Timestamp(h.timestamp.iloc[-1]).normalize() + pd.offsets.BDay(1), periods=400)
for m in ticks:
    for x in (m.get("news") or []) if m.get("type") in ("snapshot", "tick") else []:
        k = (x["timestamp"], x["category"], x["sentiment"])
        if k not in seen:
            seen.add(k); news.append({"news_id": f"L{len(news):06d}", **{c: x.get(c) for c in ("timestamp", "weekday", "window", "category", "sentiment", "strength", "headline", "tradable_from_bar")}})
    if m.get("type") == "tick" and m.get("step") not in steps and m.get("mid") is not None:
        s = m["step"]; steps.add(s); ts = days[s // 12] + pd.Timedelta(hours=8 + s % 12)
        rows.append({"timestamp": ts.strftime("%Y-%m-%d %H:%M"), "bar_end": (ts + pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M"), "weekday": ts.strftime("%a"),
                     "open": last, "high": max(last, m["mid"]), "low": min(last, m["mid"]), "close": m["mid"], "volume_lots": m.get("volume", 0), "avg_spread_usd": 1.0})
        last = m["mid"]
rows = rows[: len(rows) // 12 * 12]
pd.concat([h, pd.DataFrame(rows)], ignore_index=True).to_csv(out / "prices_hourly.csv", index=False)
pd.concat([n, pd.DataFrame(news)], ignore_index=True).to_csv(out / "news.csv", index=False); d.to_csv(out / "prices_daily.csv", index=False)
print(f"{len(rows)} live bars and {len(news)} live headlines appended -> {out}")
