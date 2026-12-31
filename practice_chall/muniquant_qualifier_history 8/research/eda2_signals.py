import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

BASE = Path(__file__).resolve().parent.parent
h = pd.read_csv(BASE / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).sort_values("timestamp").reset_index(drop=True)
d = pd.read_csv(BASE / "prices_daily.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
n = pd.read_csv(BASE / "news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)

h["ret"] = h["close"] / h["open"] - 1.0
h["log_ret"] = np.log(h["close"] / h["open"])
h["hour"] = h["timestamp"].dt.hour
h["date"] = h["timestamp"].dt.date
h["bar_idx"] = np.arange(len(h))
ts_to_idx = dict(zip(h["timestamp"], h["bar_idx"]))
n["t_idx"] = n["tradable_from_bar"].map(ts_to_idx)
n_in = n.dropna(subset=["t_idx"]).copy()
n_in["t_idx"] = n_in["t_idx"].astype(int)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)
n_in["val"] = n_in["sgn"] * n_in["strength"]
n_in["t_hour"] = n_in["tradable_from_bar"].dt.hour
n_in["t_wday"] = n_in["tradable_from_bar"].dt.strftime("%a")
n_in["pub_hour"] = n_in["timestamp"].dt.hour

closes = h["close"].values
opens = h["open"].values
rets = h["ret"].values
N = len(h)

print("=== 1. NEWS EVENT STUDY: Forward & Lagged Cumulative Returns (bps, t-stat) ===")
print("Note: ret[t_idx] = close[t_idx]/open[t_idx]-1 (FIRST tradable bar). lag k<0 uses closes before open[t_idx].")
horizons = [-12, -6, -3, -2, -1, 1, 2, 3, 4, 6, 12, 24, 36, 48, 60]
# Signed return wrt open[t_idx]: for k>0, close[t_idx + k - 1]/open[t_idx] - 1; for k<0, open[t_idx]/open[t_idx + k] - 1
def cum_ret_from_open(idxs, k):
    out = np.full(len(idxs), np.nan)
    if k > 0:
        valid = idxs + k - 1 < N
        out[valid] = closes[idxs[valid] + k - 1] / opens[idxs[valid]] - 1.0
    else:
        valid = idxs + k >= 0
        out[valid] = opens[idxs[valid]] / opens[idxs[valid] + k] - 1.0
    return out

for cat in sorted(n_in["category"].unique()):
    sub = n_in[n_in["category"] == cat]
    idx = sub["t_idx"].values
    sgn = sub["sgn"].values
    # mean signed return (pos->+1, neg->-1)
    row_m, row_t = [], []
    for k in horizons:
        r = cum_ret_from_open(idx, k) * sgn
        m = np.nanmean(r) * 1e4
        sd = np.nanstd(r, ddof=1)
        cnt = np.sum(~np.isnan(r))
        t = (np.nanmean(r) / (sd / np.sqrt(cnt))) if sd > 0 else 0
        row_m.append(f"{k}:{m:+.1f}({t:+.1f})")
    print(f"{cat:18s} [n={len(sub):4d}] " + " ".join(row_m))

print("\n=== 1b. NEWS BY CATEGORY x SENTIMENT (un-signed mean bps, t-stat) ===")
for cat in sorted(n_in["category"].unique()):
    for sent in ["positive", "negative"]:
        sub = n_in[(n_in["category"] == cat) & (n_in["sentiment"] == sent)]
        idx = sub["t_idx"].values
        parts = []
        for k in [-3, -1, 1, 2, 3, 6, 12, 24, 36]:
            r = cum_ret_from_open(idx, k)
            m = np.nanmean(r) * 1e4
            t = np.nanmean(r) / (np.nanstd(r, ddof=1) / np.sqrt(np.sum(~np.isnan(r))))
            parts.append(f"{k}:{m:+.1f}({t:+.1f})")
        print(f"{cat:18s} {sent:3s} [n={len(sub):4d}] " + " ".join(parts))

print("\n=== 1c. NEWS BY CATEGORY x WINDOW (signed mean bps & t) ===")
for cat in sorted(n_in["category"].unique()):
    for win in ["pre_open", "intraday", "after_close"]:
        sub = n_in[(n_in["category"] == cat) & (n_in["window"] == win)]
        idx = sub["t_idx"].values
        sgn = sub["sgn"].values
        parts = []
        for k in [-1, 1, 2, 3, 6, 12, 24]:
            r = cum_ret_from_open(idx, k) * sgn
            m = np.nanmean(r) * 1e4
            t = np.nanmean(r) / (np.nanstd(r, ddof=1) / np.sqrt(np.sum(~np.isnan(r))))
            parts.append(f"{k}:{m:+.1f}({t:+.1f})")
        print(f"{cat:18s} {win:11s} [n={len(sub):4d}] " + " ".join(parts))

print("\n=== 1d. NEWS CORRELATION WITH BAR RETURN BY STRENGTH QUINTILES (category x strength) ===")
for cat in sorted(n_in["category"].unique()):
    sub = n_in[n_in["category"] == cat].copy()
    sub["q"] = pd.qcut(sub["strength"], 5, labels=False)
    for k in [1, 3, 6, 12]:
        r = cum_ret_from_open(sub["t_idx"].values, k) * sub["sgn"].values
        sub[f"r{k}"] = r * 1e4
    g = sub.groupby("q")[["r1", "r3", "r6", "r12"]].mean()
    # correlation with strength
    corrs = []
    for k in [1, 3, 6, 12]:
        m = ~sub[f"r{k}"].isna()
        rho, p = stats.pearsonr(sub.loc[m, "strength"], sub.loc[m, f"r{k}"])
        corrs.append(f"r{k}:r={rho:+.3f}(p={p:.3g})")
    print(f"{cat:18s} " + " ".join(corrs) + " | q0->q4 r1:" + ",".join(f"{v:+.1f}" for v in g["r1"]) + " | r12:" + ",".join(f"{v:+.1f}" for v in g["r12"]))

print("\n=== 1e. NEWS CATEGORY x SENTIMENT x WINDOW (h=1, 3, 12, 24) - top |t| > 2.5 ===")
rows = []
for (cat, sent, win), sub in n_in.groupby(["category", "sentiment", "window"]):
    idx = sub["t_idx"].values
    for k in [1, 2, 3, 6, 12, 24]:
        r = cum_ret_from_open(idx, k)
        m = np.nanmean(r) * 1e4
        t = np.nanmean(r) / (np.nanstd(r, ddof=1) / np.sqrt(np.sum(~np.isnan(r))))
        if abs(t) > 2.5:
            rows.append((abs(t), cat, sent, win, len(sub), k, m, t))
for row in sorted(rows, reverse=True)[:40]:
    print(f"  {row[1]:18s} {row[2]:8s} {row[3]:11s} n={row[4]:4d} h={row[5]:2d} mean={row[6]:+6.2f}bps t={row[7]:+5.2f}")

print("\n=== 1f. NEWS: PER-BAR RETURN OFFSET j=0..11 AFTER tradable_from_bar (signed bps, t) ===")
for cat in sorted(n_in["category"].unique()):
    sub = n_in[n_in["category"] == cat]
    idx = sub["t_idx"].values
    sgn = sub["sgn"].values
    parts = []
    for j in range(-2, 12):
        valid = (idx + j >= 0) & (idx + j < N)
        r = rets[idx[valid] + j] * sgn[valid]
        m = r.mean() * 1e4
        t = r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))
        parts.append(f"{j:+d}:{m:+.1f}({t:+.1f})")
    print(f"{cat:18s} " + " ".join(parts))

print("\n=== 2. RETURN AUTOCORRELATION (hourly lags 1..48, plus daily lags 1..30) ===")
hr_ac = []
for lag in range(1, 49):
    r0, r1 = rets[:-lag], rets[lag:]
    rho = np.corrcoef(r0, r1)[0, 1]
    t = rho * np.sqrt(len(r0))
    if abs(t) > 2.0 or lag <= 15:
        hr_ac.append(f"L{lag}:{rho:+.4f}(t={t:+.2f})")
print("Hourly:", " ".join(hr_ac))

# Return autocorrelation of |ret| (volatility clustering)
abs_r = np.abs(rets)
print("Hourly |ret| AC:", " ".join(f"L{lag}:{np.corrcoef(abs_r[:-lag], abs_r[lag:])[0,1]:+.4f}" for lag in [1,2,3,6,12,24,36,60,120]))

# Daily return AC
d["ret"] = d["close"] / d["open"] - 1.0
dr = d["ret"].values
d_ac = []
for lag in range(1, 31):
    rho = np.corrcoef(dr[:-lag], dr[lag:])[0, 1]
    t = rho * np.sqrt(len(dr) - lag)
    if abs(t) > 1.8 or lag <= 10:
        d_ac.append(f"L{lag}:{rho:+.4f}(t={t:+.2f})")
print("Daily:", " ".join(d_ac))

# Variance ratio test (hourly and daily)
print("\n=== 2b. VARIANCE RATIO (hourly) ===")
lret = np.log(h["close"] / h["open"]).values
for k in [2, 3, 4, 6, 12, 24, 36, 60, 120, 240, 600]:
    kr = np.array([lret[i:i+k].sum() for i in range(0, len(lret)-k+1)])
    vr = np.var(kr, ddof=1) / (k * np.var(lret, ddof=1))
    # Lo-MacKinlay approx z under homoskedasticity
    z = (vr - 1) / np.sqrt(2 * (2*k - 1) * (k - 1) / (3 * k * len(lret)))
    print(f"  k={k:3d}: VR={vr:.4f} z={z:+.2f}")

print("\n=== 2c. AUTOCORRELATION OF HOURLY RETURN BY HOUR OF DAY (ret[h] vs ret[prev_bar]) ===")
for hr in range(8, 20):
    mask = h["hour"].values == hr
    idxs = np.where(mask & (np.arange(N) > 0))[0]
    r0 = rets[idxs - 1]
    r1 = rets[idxs]
    rho = np.corrcoef(r0, r1)[0, 1]
    t = rho * np.sqrt(len(idxs))
    # also vs same hour yesterday
    idxs2 = np.where(mask & (np.arange(N) >= 12))[0]
    rho2 = np.corrcoef(rets[idxs2 - 12], rets[idxs2])[0, 1]
    t2 = rho2 * np.sqrt(len(idxs2))
    print(f"  h={hr:02d}: vs prev={rho:+.4f}(t={t:+.2f}) | vs yday_same_h={rho2:+.4f}(t={t2:+.2f})")

print("\n=== 2d. VOLATILITY/SPREAD/VOLUME/CANDLE PREDICTING NEXT RETURN ===")
h["range_pct"] = (h["high"] - h["low"]) / h["open"]
h["body_pct"] = (h["close"] - h["open"]) / h["open"]
h["clv"] = np.where(h["high"] > h["low"], (h["close"] - h["low"]) / (h["high"] - h["low"]) - 0.5, 0.0)
h["uwick"] = (h["high"] - np.maximum(h["open"], h["close"])) / h["open"]
h["lwick"] = (np.minimum(h["open"], h["close"]) - h["low"]) / h["open"]
h["log_vol"] = np.log1p(h["volume_lots"])
h["vol_z"] = (h["volume_lots"] - h.groupby("hour")["volume_lots"].transform("mean")) / h.groupby("hour")["volume_lots"].transform("std")
h["spr_z"] = (h["avg_spread_usd"] - h.groupby("hour")["avg_spread_usd"].transform("mean")) / h.groupby("hour")["avg_spread_usd"].transform("std")
h["rng_z"] = (h["range_pct"] - h.groupby("hour")["range_pct"].transform("mean")) / h.groupby("hour")["range_pct"].transform("std")
h["signed_vol"] = np.sign(h["ret"]) * h["volume_lots"]
h["next_r1"] = h["ret"].shift(-1)
h["next_r3"] = h["close"].shift(-3) / h["open"].shift(-1) - 1.0
h["next_r12"] = h["close"].shift(-12) / h["open"].shift(-1) - 1.0

for col in ["ret", "range_pct", "body_pct", "clv", "uwick", "lwick", "volume_lots", "log_vol", "vol_z", "avg_spread_usd", "spr_z", "rng_z", "signed_vol"]:
    parts = []
    for target in ["next_r1", "next_r3", "next_r12"]:
        m = h[[col, target]].dropna()
        rho, p = stats.pearsonr(m[col], m[target])
        parts.append(f"{target}:{rho:+.4f}(t={rho*np.sqrt(len(m)):+.2f})")
    print(f"  {col:14s} " + " ".join(parts))

print("\n=== 2e. NEWS TIMING & STRENGTH STRUCTURE ===")
n_in["strength_yr"] = n_in["timestamp"].dt.year
print("Category mean strength by sentiment:")
print(n_in.groupby(["category", "sentiment"])["strength"].agg(["count", "mean", "std"]).to_string())
print("\nNews count by pub_hour x category:")
print(pd.crosstab(n_in["pub_hour"], n_in["category"]).to_string())
print("\nNews minute_of_hour vs category (mean, std):")
print(n_in.groupby("category").apply(lambda g: pd.Series({"min_mean": g["timestamp"].dt.minute.mean(), "min_std": g["timestamp"].dt.minute.std(), "min_0_5": (g["timestamp"].dt.minute < 5).mean(), "min_55_59": (g["timestamp"].dt.minute >= 55).mean()})).to_string())
print("\nNews duplicate timestamps breakdown:")
dups = n_in[n_in["timestamp"].duplicated(keep=False)].sort_values("timestamp")
print("Same-ts pairs count:", len(dups), "unique ts:", dups["timestamp"].nunique())
print("Same-ts category counts:", dups["category"].value_counts().to_dict())
print(dups.head(12)[["timestamp", "window", "category", "sentiment", "strength", "tradable_from_bar"]].to_string())
print("\nNews strength histogram (bins of 0.1):")
for cat in sorted(n_in["category"].unique()):
    sub = n_in[n_in["category"] == cat]
    hist, _ = np.histogram(sub["strength"], bins=np.linspace(0, 1, 11))
    print(f"  {cat:18s}: {hist.tolist()}")
