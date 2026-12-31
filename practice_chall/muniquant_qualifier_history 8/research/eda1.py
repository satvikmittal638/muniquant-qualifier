import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
h = pd.read_csv(BASE / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).sort_values("timestamp").reset_index(drop=True)
d = pd.read_csv(BASE / "prices_daily.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
n = pd.read_csv(BASE / "news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)

print("=== HOURLY ===")
print(h.shape, h["timestamp"].min(), "->", h["timestamp"].max())
print(h.isna().sum().to_dict())
print("Weekdays:", h["weekday"].value_counts().to_dict())
print("Hours:", sorted(h["timestamp"].dt.hour.unique().tolist()))
print("Bars per day value counts:", h.groupby(h["timestamp"].dt.date).size().value_counts().to_dict())
print("Price range:", h["low"].min(), h["high"].max(), "start:", h["open"].iloc[0], "end:", h["close"].iloc[-1])
print("Close tick sizes (mod 0.5):", (h["close"] * 2 % 1).abs().max(), "min diff:", h["close"].diff().abs().replace(0, np.nan).min())
print("Spread value counts:", h["avg_spread_usd"].value_counts().sort_index().to_dict())
print("Volume stats:", h["volume_lots"].describe().to_dict())

# Check open == prev close
gap = (h["open"].values[1:] - h["close"].values[:-1])
print("Max |open_t - close_{t-1}|:", np.abs(gap).max())

# Check daily consistency
print("\n=== DAILY ===")
print(d.shape, d["date"].min(), "->", d["date"].max())
print("Daily close vs last hourly close max diff:", np.abs(d["close"].values - h.groupby(h["timestamp"].dt.date)["close"].last().values).max())

# Returns
h["ret"] = h["close"] / h["open"] - 1.0
h["log_ret"] = np.log(h["close"] / h["open"])
h["hour"] = h["timestamp"].dt.hour
h["date"] = h["timestamp"].dt.date
h["range_pct"] = (h["high"] - h["low"]) / h["open"]
h["year"] = h["timestamp"].dt.year
h["month"] = h["timestamp"].dt.month
h["dom"] = h["timestamp"].dt.day
h["doy"] = h["timestamp"].dt.dayofyear
h["half"] = np.where(np.arange(len(h)) < len(h) // 2, "H1", "H2")
h["q_idx"] = np.arange(len(h)) // (len(h) // 4 + 1)

print("\n=== OVERALL HOURLY RETURN STATS ===")
print(f"mean={h['ret'].mean()*1e4:.3f} bps, std={h['ret'].std()*1e4:.3f} bps, skew={h['ret'].skew():.3f}, kurt={h['ret'].kurt():.3f}")
print(f"min={h['ret'].min()*1e4:.1f} bps, max={h['ret'].max()*1e4:.1f} bps")
print(f"Buy&hold Sharpe (ann, 252*12): {h['ret'].mean()/h['ret'].std()*np.sqrt(252*12):.3f}")
print(f"Buy&hold Sharpe (session 2040): {h['ret'].mean()/h['ret'].std()*np.sqrt(2040):.3f}")
print("By year:")
print(h.groupby("year")["ret"].agg(["count", lambda x: x.mean()*1e4, lambda x: x.std()*1e4, lambda x: x.mean()/x.std()*np.sqrt(2040)]).rename(columns={"<lambda_0>":"mean_bps","<lambda_1>":"std_bps","<lambda_2>":"sr_2040"}))

print("\n=== RETURN BY HOUR ===")
by_h = h.groupby("hour").agg(
    n=("ret","count"),
    mean_bps=("ret", lambda x: x.mean()*1e4),
    std_bps=("ret", lambda x: x.std()*1e4),
    t=("ret", lambda x: x.mean()/x.std()*np.sqrt(len(x))),
    vol=("volume_lots","mean"),
    spread=("avg_spread_usd","mean"),
    skew=("ret","skew"),
    kurt=("ret","kurt"),
)
print(by_h.to_string())

print("\n=== RETURN BY WEEKDAY ===")
by_w = h.groupby("weekday").agg(
    n=("ret","count"),
    mean_bps=("ret", lambda x: x.mean()*1e4),
    std_bps=("ret", lambda x: x.std()*1e4),
    t=("ret", lambda x: x.mean()/x.std()*np.sqrt(len(x))),
)
print(by_w.reindex(["Mon","Tue","Wed","Thu","Fri"]).to_string())

print("\n=== RETURN BY WEEKDAY x HOUR (mean bps, t-stat) ===")
piv_m = h.pivot_table(index="weekday", columns="hour", values="ret", aggfunc=lambda x: x.mean()*1e4).reindex(["Mon","Tue","Wed","Thu","Fri"])
piv_t = h.pivot_table(index="weekday", columns="hour", values="ret", aggfunc=lambda x: x.mean()/x.std()*np.sqrt(len(x))).reindex(["Mon","Tue","Wed","Thu","Fri"])
print("Mean bps:")
print(piv_m.round(2).to_string())
print("t-stat:")
print(piv_t.round(2).to_string())

print("\n=== DAILY RETURN STATS ===")
d["ret"] = d["close"] / d["open"] - 1.0
d["year"] = d["date"].dt.year
d["month"] = d["date"].dt.month
d["dom"] = d["date"].dt.day
d["woy"] = d["date"].dt.isocalendar().week.astype(int)
print(d.groupby("weekday")["ret"].agg(n="count", mean_bps=lambda x:x.mean()*1e4, std_bps=lambda x:x.std()*1e4, t=lambda x:x.mean()/x.std()*np.sqrt(len(x))).reindex(["Mon","Tue","Wed","Thu","Fri"]).to_string())
print("\nBy Month:")
print(d.groupby("month")["ret"].agg(n="count", mean_bps=lambda x:x.mean()*1e4, std_bps=lambda x:x.std()*1e4, t=lambda x:x.mean()/x.std()*np.sqrt(len(x))).to_string())
print("\nBy Day of Month:")
dom_s = d.groupby("dom")["ret"].agg(n="count", mean_bps=lambda x:x.mean()*1e4, std_bps=lambda x:x.std()*1e4, t=lambda x:x.mean()/x.std()*np.sqrt(len(x)))
print(dom_s.to_string())

print("\n=== NEWS ===")
print(n.shape, n["timestamp"].min(), "->", n["timestamp"].max())
print(n.isna().sum().to_dict())
print("Unique headlines count:", n["headline"].nunique())
print("Sample unique headlines:", n["headline"].unique()[:30])
print("Categories:", n["category"].value_counts().to_dict())
print("Windows:", n["window"].value_counts().to_dict())
print("Sentiment:", n["sentiment"].value_counts().to_dict())
print("Strength describe:", n["strength"].describe().to_dict())
print("Category x Sentiment:")
print(pd.crosstab(n["category"], n["sentiment"]))
print("Category x Window:")
print(pd.crosstab(n["category"], n["window"]))
print("Category x Weekday:")
print(pd.crosstab(n["category"], n["weekday"])[["Mon","Tue","Wed","Thu","Fri"]])
print("News hour distribution:")
print(n["timestamp"].dt.hour.value_counts().sort_index().to_dict())
print("News minute stats (check clustering):", n["timestamp"].dt.minute.value_counts().sort_index().describe().to_dict())
print("News per day:", n.groupby(n["timestamp"].dt.date).size().describe().to_dict())
print("News per tradable_from_bar:", n.groupby("tradable_from_bar").size().value_counts().sort_index().to_dict())
print("News ID prefix:", n["news_id"].str.split("-").str[0].value_counts().head(10).to_dict())
print("Tradable bars outside hourly timestamps:", (~n["tradable_from_bar"].isin(h["timestamp"])).sum())
print("Sample news outside hourly timestamps:")
print(n[~n["tradable_from_bar"].isin(h["timestamp"])].head(10))
print("News by year:")
print(n.groupby(n["timestamp"].dt.year).size().to_dict())
print("Duplicate timestamps in news:", n["timestamp"].duplicated().sum())
print("Check news headline == f'{cat}: {sent} development':", (n["headline"] != n["category"].str.replace("_"," ").str.title() + ": " + n["sentiment"] + " development").sum())
print("Non-matching headlines if any:")
mask = n["headline"] != n["category"].str.replace("_"," ").str.title() + ": " + n["sentiment"] + " development"
if mask.any():
    print(n[mask][["category","sentiment","headline"]].drop_duplicates().head(20))
