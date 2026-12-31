"""Reproduce the historical signal tables. No server access or external data."""
from collections import defaultdict
from datetime import date
from math import log
from statistics import mean, stdev

from my_bot import Day, history


def audit():
    groups = defaultdict(list)
    for stamp, opening, closing, events in history():
        hour = int(stamp[11:13])
        weekday = date.fromisoformat(stamp[:10]).weekday()
        if hour == 8:
            day, moves = Day(), []
        for event in events:
            day.on_headline(event, hour)
        moves.append(10000 * log(closing / opening))
        if hour != 19:
            continue
        key = ("before 2025" if stamp[:4] < "2025" else stamp[:4])
        groups[f"{key} negative pre-open production {day.production is not None}"].append(sum(moves))
        if weekday == 1:
            groups[f"Tue positive pre-open disruption {day.supply}"].append(sum(moves))
        if weekday == 2:
            groups[f"Wed negative intraday research {day.analyst is not None}"].append(sum(moves))
            if day.analyst:
                moves_after = moves[day.analyst - 8:]
                groups["Wed from eligible analyst open to close"].append(sum(moves_after))
                if day.analyst == 19:
                    groups["Wed analyst eligible at 19 only"].append(moves_after[0])
    print("Log returns in basis points. Full days except the timed Wednesday rows.")
    print(f"{'Condition':48} {'n':>5} {'Mean':>8} {'SD':>8}")
    for group, values in sorted(groups.items()):
        print(f"{group:48} {len(values):5d} {mean(values):8.2f} {stdev(values):8.2f}")


if __name__ == "__main__":
    audit()
