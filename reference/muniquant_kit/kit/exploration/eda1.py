import sys, numpy as np, pandas as pd
D = sys.argv[1]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
h = pd.read_csv(D + "/prices_hourly.csv", parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
n = pd.read_csv(D + "/news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)
h["r"] = (h["close"] / h["open"] - 1) * 1e4   # bar return in bps (open = prev close)
h["hour"] = h.timestamp.dt.hour; h["date"] = h.timestamp.dt.normalize()
h["dom"] = h.timestamp.dt.day; h["month"] = h.timestamp.dt.month; h["year"] = h.timestamp.dt.year
print("bars", len(h), "days", h.date.nunique(), "price range", h.close.min(), h.close.max())
print("open==prev close:", (h.open.values[1:] == h.close.values[:-1]).mean())
print("r bps: mean %.3f sd %.2f  |  by hour sd:" % (h.r.mean(), h.r.std()))
def tt(g):
    return pd.Series({"n": len(g), "mean": g.mean(), "sd": g.std(), "t": g.mean() / g.std() * np.sqrt(len(g)) if g.std() > 0 else 0})
print(h.groupby("hour").r.apply(tt).unstack().round(2))
print(h.groupby("weekday").r.apply(tt).unstack().round(2))
print("--- weekday x hour mean (bps) / t")
pm = h.pivot_table(index="weekday", columns="hour", values="r", aggfunc="mean").round(1)
pt = h.pivot_table(index="weekday", columns="hour", values="r", aggfunc=lambda g: g.mean() / g.std() * np.sqrt(len(g))).round(1)
print(pm); print(pt)
print("--- month"); print(h.groupby("month").r.apply(tt).unstack().round(2))
print("--- year"); print(h.groupby("year").r.apply(tt).unstack().round(2))
# trading-day-of-month
dd = h.groupby("date").agg(o=("open", "first"), c=("close", "last"), on=("r", "first")).reset_index()
dd["dr"] = (dd.c / dd.o - 1) * 1e4; dd["ym"] = dd.date.dt.to_period("M")
dd["tdom"] = dd.groupby("ym").cumcount() + 1; dd["tdte"] = dd.groupby("ym").cumcount(ascending=False)
dd["wd"] = dd.date.dt.day_name().str[:3]
print("--- daily ret by weekday"); print(dd.groupby("wd").dr.apply(tt).unstack().round(2))
print("--- daily ret by trading day of month"); print(dd.groupby("tdom").dr.apply(tt).unstack().round(2))
print("--- daily ret by tdays to month end"); print(dd.groupby("tdte").dr.apply(tt).unstack().round(2).head(8))
# autocorr
r = h.r.values
print("--- hourly autocorr lags 1..24:", np.round([np.corrcoef(r[k:], r[:-k])[0, 1] for k in range(1, 25)], 3))
d = dd.dr.values
print("--- daily autocorr lags 1..10:", np.round([np.corrcoef(d[k:], d[:-k])[0, 1] for k in range(1, 11)], 3))
# intraday (excl overnight bar) vs overnight
ov = h[h.hour == 8].r.values; intr = h[h.hour > 8].groupby("date").r.sum().values
print("corr(overnight, rest of day) %.3f ; corr(rest of day, next overnight) %.3f" % (np.corrcoef(ov, intr)[0, 1], np.corrcoef(intr[:-1], ov[1:])[0, 1]))
print("--- volume / spread by hour"); print(h.groupby("hour")[["volume_lots", "avg_spread_usd"]].mean().round(2).T)
print("--- news counts"); print(n.groupby(["category", "sentiment"]).size().unstack())
print(n.groupby(["window", "weekday"]).size().unstack())
print(n.strength.describe().round(3)); print(n.headline.nunique(), "unique headlines")
print(n.groupby("category").strength.mean().round(3))
