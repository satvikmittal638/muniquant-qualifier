"""Offline journal report. This process never connects to the exchange."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median


def summarize(path):
    lines = path.read_bytes().split(b"\n")
    events = [json.loads(x) for x in lines[:-1] if x]
    ticks = {e["message"]["step"]: e["wall"] for e in events if e["kind"] == "tick"}
    hits = {e["step"] for e in events if e["kind"] == "prefetch_used"}
    sent = {e["request_id"]: e for e in events if e["kind"] == "intent"}
    counts = Counter(e["kind"] for e in events)
    print("Last step", max(ticks, default=-1), "events", dict(counts))
    for label, keep in [("prefetched", True), ("standard", False)]:
        rows = []
        for e in events:
            if e["kind"] != "fill" or (e["step"] in hits) != keep:
                continue
            intent = sent[e["request_id"]]
            wait_ms = (intent["wall"] - ticks[e["step"]]) * 1000
            rows.append((wait_ms, e["rtt_ms"]))
        if rows:
            print(
                label,
                "fills",
                len(rows),
                "median tick log to intent ms",
                round(median(w for w, _ in rows), 2),
                "median order RTT ms",
                round(median(r for _, r in rows), 2),
            )
    return counts


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
