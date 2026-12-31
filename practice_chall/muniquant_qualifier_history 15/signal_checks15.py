"""Recalculate the main observations from challenge 15 without any API calls."""
import math
import statistics
from collections import defaultdict
from backtest15 import history


def describe(label, items):
    if items:
        print(f"{label:<36} {len(items):4} {statistics.mean(items):+8.2f} {statistics.stdev(items):8.2f}")


def main():
    bars, news = history()
    events = defaultdict(list)
    def change(a,b):
        return 10000 * math.log(float(b) / float(a))

    for i in range(0, len(bars), 12):
        first, last = bars[i], bars[i+11]
        year, wd = first["timestamp"][:4], first["weekday"]
        seen = set()
        for b in bars[i:i+12]:
            for item in news[b["timestamp"]]:
                if (item["category"] in ("TRADE_POLICY", "INVENTORIES")
                        and item["sentiment"] == "positive" and "08:00" <= item["timestamp"][11:] < "12:00"
                        and item["timestamp"][:10] == first["timestamp"][:10]):
                    seen.add(item["category"])
            if len(seen) == 2:
                move = change(b["open"], last["close"])
                events["Morning pair"].append(move)
                events["Morning pair " + year].append(move)
                break
        day_move = change(first["open"], last["close"])
        if wd == "Thu" and not any(n["category"] == "PRODUCTION" and n["sentiment"] == "positive"
                                   and n["window"] == "pre_open" for n in news[first["timestamp"]]):
            events["No Thu production " + ("through 2024" if year <= "2024" else "2025 onward")].append(day_move)
        if wd == "Fri":
            events["Friday"].append(day_move)
        if wd == "Mon":
            events["Monday " + ("Jan-Jun" if first["timestamp"][5:7] <= "06" else "Jul-Dec")].append(day_move)
        if wd == "Tue" and i and float(first["open"]) < float(bars[i-12]["open"]):
            events["Tuesday open after down Monday"].append(change(first["open"], first["close"]))
        if wd == "Tue" and i>=36 and float(first["open"]) > float(bars[i-36]["open"]):
            events["Tue from 09 after 3-day gain"].append(change(bars[i+1]["open"], last["close"]))
        if wd == "Wed":
            events["Wed from 14"].append(change(bars[i+6]["open"], last["close"]))
    print("Gross log returns in basis points before costs, each rule measured separately")
    print(f"{'Condition':<36}    N     Mean       SD")
    for label in sorted(events):
        describe(label, events[label])


if __name__ == "__main__":
    main()
