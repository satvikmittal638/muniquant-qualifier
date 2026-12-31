"""Game timestamps and headline batches, independent of server wall time."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta


def stamp(value):
    return value.strftime("%Y-%m-%d %H:%M")


def next_bar(bar):
    t = datetime.fromisoformat(bar)
    if t.hour < 19:
        return stamp(t + timedelta(hours=1))
    t = t.replace(hour=8) + timedelta(days=1)
    while t.weekday() >= 5:
        t += timedelta(days=1)
    return stamp(t)


def grouped(news):
    by_time = defaultdict(list)
    for row in news.to_dict("records"):
        for key in ("timestamp", "tradable_from_bar"):
            row[key] = stamp(row[key])
        by_time[row["tradable_from_bar"]].append(row)
    return by_time


def merge_news(existing, incoming):
    """Union two feeds with potentially different IDs. Preserve within-feed multiplicity."""

    def identity(e):
        return tuple(
            e.get(k)
            for k in (
                "timestamp",
                "tradable_from_bar",
                "category",
                "sentiment",
                "strength",
                "window",
                "headline",
            )
        )

    seen = Counter(identity(e) for e in existing)
    combined = list(existing)
    for e in incoming:
        k = identity(e)
        if seen[k]:
            seen[k] -= 1
        else:
            combined.append(e)
    return combined
