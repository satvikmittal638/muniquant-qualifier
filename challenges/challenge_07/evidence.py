"""Reproduce the challenge 7 signal comparison. All changes are in basis points."""
from statistics import fmean
from backtest import COST, feed

def event(news, category, window, sentiment="positive"):
    return any(n["category"] == category and n["window"] == window and n["sentiment"] == sentiment
               for n in news)

def inspect(data):
    for j in range(0,len(data),12):
        bars = data[j:j+12]
        first, morning = bars[0]
        analyst = [h for h in range(11,15)
                   if event(bars[h-8][1], "ANALYST_RESEARCH", "intraday")]
        op = float(bars[6][0]["open"])
        close = float(bars[7][0]["close"])
        yield {
            "weekday": first["weekday"],
            "geo": event(morning, "GEOPOLITICS", "after_close", "negative"),
            "inventory": event(morning, "INVENTORIES", "pre_open"),
            "demand": event(morning, "PHYSICAL_DEMAND", "pre_open"),
            "analyst": bool(analyst),
            "late": 14 in analyst,
            "day": 10000 * (float(bars[-1][0]["close"]) / float(first["open"]) - 1),
            "afternoon": 10000 * (close/op - 1),
            "net": 10000 * (close*(1-COST)/op - (1+COST)),
        }

def report(rows):
    for key,weekdays,period in [
            ("geo", ("Wed",), "day"), ("inventory", ("Thu",), "day"),
            ("demand", ("Mon","Tue","Fri"), "day"), ("analyst", None, "afternoon")]:
        for present in (False,True):
            vals = [r[period] for r in rows if (not weekdays or r["weekday"] in weekdays)
                    and r[key] == present]
            print(f"{key:10} {str(present):5} {len(vals):4}  {fmean(vals):+7.2f} bp")
    for late in (False, True):
        for demand in (False, True):
            vals = [r["net"] for r in rows if r["analyst"] and r["late"]==late and r["demand"]==demand]
            print(f"late={late!s:5} demand={demand!s:5} n={len(vals):3} after costs {fmean(vals):+6.2f} bp")

if __name__ == "__main__":
    days = list(inspect(feed()))
    for name,period in [("All", days), ("First 850", days[:850]), ("Final 455", days[850:])]:
        print(name)
        report(period)
