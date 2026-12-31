import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import lightgbm as lgb

BASE = Path(__file__).resolve().parent.parent
h = pd.read_csv(BASE / "prices_hourly.csv", parse_dates=["timestamp", "bar_end"]).sort_values("timestamp").reset_index(drop=True)
n = pd.read_csv(BASE / "news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)

h["ret"] = h["close"] / h["open"] - 1.0
h["hour"] = h["timestamp"].dt.hour
h["date"] = h["timestamp"].dt.date
h["year"] = h["timestamp"].dt.year
h["bar_idx"] = np.arange(len(h))
ts_to_idx = dict(zip(h["timestamp"], h["bar_idx"]))
n["t_idx"] = n["tradable_from_bar"].map(ts_to_idx)
n_in = n.dropna(subset=["t_idx"]).copy()
n_in["t_idx"] = n_in["t_idx"].astype(int)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)
n_in["val"] = n_in["sgn"] * n_in["strength"]
n_in["pos"] = (n_in["sentiment"] == "positive").astype(float)
n_in["neg"] = (n_in["sentiment"] == "negative").astype(float)
n_in["pos_str"] = n_in["pos"] * n_in["strength"]
n_in["neg_str"] = n_in["neg"] * n_in["strength"]

N = len(h)
cats = sorted(n_in["category"].unique())

print("=== 1. NEWS STRUCTURE: YEARLY COUNTS, SENTIMENT BALANCE, WINDOW BALANCE ===")
n_in["year"] = n_in["timestamp"].dt.year
print("Category counts by year:")
print(pd.crosstab(n_in["category"], n_in["year"]))
print("\nPositive rate by category x year:")
print(n_in.pivot_table(index="category", columns="year", values="pos", aggfunc="mean").round(3))

print("\n=== 2. NEWS COUNT PER BAR/DAY CORRELATIONS (ARE NEWS ARRIVALS COUPLED?) ===")
day_cat = n_in.pivot_table(index=n_in["tradable_from_bar"].dt.date, columns="category", values="news_id", aggfunc="count", fill_value=0)
print("Daily category count mean/var:")
print(pd.DataFrame({"mean": day_cat.mean(), "var": day_cat.var(), "fano": day_cat.var() / day_cat.mean()}).round(3))
print("\nDaily category count corr:")
print((day_cat.corr() * 100).round(0).astype(int))

day_val = n_in.pivot_table(index=n_in["tradable_from_bar"].dt.date, columns="category", values="sgn", aggfunc="sum", fill_value=0)
print("\nDaily category net-sentiment corr:")
print((day_val.corr() * 100).round(0).astype(int))

# Autocorrelation of daily category net-sentiment and count!
print("\nDaily category count & net-sentiment lag-1..3 AC:")
for c in cats:
    xc = day_cat[c].values
    xv = day_val[c].values
    ac_c = [np.corrcoef(xc[:-l], xc[l:])[0,1] for l in [1,2,3]]
    ac_v = [np.corrcoef(xv[:-l], xv[l:])[0,1] for l in [1,2,3]]
    print(f"  {c:18s} cnt_AC={[round(x,3) for x in ac_c]} sgn_AC={[round(x,3) for x in ac_v]}")

print("\n=== 3. NEWS INTERACTIONS & BAR-LEVEL REGRESSION ===")
feat = pd.DataFrame(index=h.index)
# Per-bar news counts, signed sums, strength sums, pos/neg counts
for c in cats:
    sub = n_in[n_in["category"] == c]
    feat[f"{c}_cnt"] = sub.groupby("t_idx").size().reindex(h.index, fill_value=0).values
    feat[f"{c}_pos"] = sub.groupby("t_idx")["pos"].sum().reindex(h.index, fill_value=0).values
    feat[f"{c}_neg"] = sub.groupby("t_idx")["neg"].sum().reindex(h.index, fill_value=0).values
    feat[f"{c}_sgn"] = sub.groupby("t_idx")["sgn"].sum().reindex(h.index, fill_value=0).values
    feat[f"{c}_val"] = sub.groupby("t_idx")["val"].sum().reindex(h.index, fill_value=0).values
    feat[f"{c}_str"] = sub.groupby("t_idx")["strength"].sum().reindex(h.index, fill_value=0).values

feat["all_cnt"] = feat[[f"{c}_cnt" for c in cats]].sum(axis=1)
feat["all_sgn"] = feat[[f"{c}_sgn" for c in cats]].sum(axis=1)
feat["all_val"] = feat[[f"{c}_val" for c in cats]].sum(axis=1)
feat["all_str"] = feat[[f"{c}_str" for c in cats]].sum(axis=1)
feat["big4_cnt"] = feat[[f"{c}_cnt" for c in ["INVENTORIES","MACRO","PRODUCTION","ENERGY_COSTS"]]].sum(axis=1)
feat["big4_sgn"] = feat[[f"{c}_sgn" for c in ["INVENTORIES","MACRO","PRODUCTION","ENERGY_COSTS"]]].sum(axis=1)
feat["oth5_cnt"] = feat["all_cnt"] - feat["big4_cnt"]
feat["oth5_sgn"] = feat["all_sgn"] - feat["big4_sgn"]

# Window-specific aggregate features
for win in ["pre_open", "intraday", "after_close"]:
    sub = n_in[n_in["window"] == win]
    feat[f"{win}_cnt"] = sub.groupby("t_idx").size().reindex(h.index, fill_value=0).values
    feat[f"{win}_sgn"] = sub.groupby("t_idx")["sgn"].sum().reindex(h.index, fill_value=0).values
    feat[f"{win}_val"] = sub.groupby("t_idx")["val"].sum().reindex(h.index, fill_value=0).values

# Also news volatility prediction!
print("News features predicting CURRENT BAR |ret|, range, volume, spread, ret, next_r1, next_r12:")
targets = {
    "ret0": h["ret"],
    "abs_ret0": h["ret"].abs(),
    "range0": (h["high"] - h["low"]) / h["open"],
    "vol0": h["volume_lots"],
    "r3": h["close"].shift(-2) / h["open"] - 1.0,
    "r12": h["close"].shift(-11) / h["open"] - 1.0,
    "r24": h["close"].shift(-23) / h["open"] - 1.0,
}
# Check on intraday bars (hour != 8) AND on open bars (hour == 8)
for label, m_bar in [("ALL", np.ones(N, bool)), ("H==8", (h["hour"]==8).values), ("H!=8", (h["hour"]!=8).values)]:
    print(f"\n  [{label}] Top |t| > 2.5 correlations (news at bar t vs targets):")
    hits = []
    for col in feat.columns:
        x = feat[col].values[m_bar]
        if np.std(x) == 0: continue
        for tname, yser in targets.items():
            y = yser.values[m_bar]
            ok = np.isfinite(y)
            rho = np.corrcoef(x[ok], y[ok])[0, 1]
            t = rho * np.sqrt(ok.sum())
            if abs(t) > 2.5:
                hits.append((abs(t), col, tname, rho, t))
    for _, col, tname, rho, t in sorted(hits, reverse=True)[:35]:
        print(f"    {col:26s} -> {tname:8s}: r={rho:+.4f} (t={t:+.2f})")

print("\n=== 4. CHECK BIG4 DAILY/OPEN-BAR NEWS EFFECTS (exact pre-08:00 bundle) ===")
d_idx = h.index[h["hour"] == 8]
# Aggregate after_close + pre_open by tradable bar
df8 = feat.loc[d_idx].copy()
df8["ret_08"] = h.loc[d_idx, "ret"].values
df8["ret_day"] = (h.loc[d_idx + 11, "close"].values / h.loc[d_idx, "open"].values - 1.0)
df8["ret_2d"] = (pd.Series(h["close"].values).shift(-23).loc[d_idx].values / h.loc[d_idx, "open"].values - 1.0)
df8["ret_intraday"] = (h.loc[d_idx + 11, "close"].values / h.loc[d_idx + 1, "open"].values - 1.0)
df8["abs_day"] = np.abs(df8["ret_day"])
# Check pairwise products of big4 sgn/pos/neg!
b4 = ["INVENTORIES", "MACRO", "PRODUCTION", "ENERGY_COSTS"]
for i in range(4):
    for j in range(i, 4):
        c1, c2 = b4[i], b4[j]
        df8[f"{c1[:3]}x{c2[:3]}_sgn"] = df8[f"{c1}_sgn"] * df8[f"{c2}_sgn"]
        df8[f"{c1[:3]}x{c2[:3]}_cnt"] = df8[f"{c1}_cnt"] * df8[f"{c2}_cnt"]
for c1 in b4:
    df8[f"{c1[:3]}_imb"] = (df8[f"{c1}_pos"] - df8[f"{c1}_neg"]) / np.maximum(df8[f"{c1}_cnt"], 1)
    df8[f"{c1[:3]}_net_pos"] = (df8[f"{c1}_sgn"] > 0).astype(float)
    df8[f"{c1[:3]}_net_neg"] = (df8[f"{c1}_sgn"] < 0).astype(float)
hits = []
for col in df8.columns:
    if col.startswith("ret_") or col.startswith("abs_"): continue
    x = df8[col].values
    if np.std(x) == 0: continue
    for tname in ["ret_08", "ret_day", "ret_intraday", "ret_2d", "abs_day"]:
        y = df8[tname].values
        ok = np.isfinite(y)
        rho = np.corrcoef(x[ok], y[ok])[0, 1]
        t = rho * np.sqrt(ok.sum())
        if abs(t) > 2.3:
            hits.append((abs(t), col, tname, rho, t))
print("  Top open-bar (n=1566 days) correlations |t|>2.3:")
for _, col, tname, rho, t in sorted(hits, reverse=True)[:35]:
    print(f"    {col:26s} -> {tname:12s}: r={rho:+.4f} (t={t:+.2f})")

print("\n=== 5. CHECK NEWS COUNT AT BAR t BY tradable_from_bar HOUR vs ABS RET (does news drive vol or jump?) ===")
for hr in [8, 9, 10, 14, 15, 18]:
    m = (h["hour"] == hr).values
    r = np.corrcoef(feat["all_cnt"].values[m], h["ret"].abs().values[m])[0, 1]
    rv = np.corrcoef(feat["all_cnt"].values[m], h["volume_lots"].values[m])[0, 1]
    rs = np.corrcoef(feat["all_sgn"].values[m], h["ret"].values[m])[0, 1]
    print(f"  h={hr:02d}: corr(cnt,|ret|)={r:+.3f}, corr(cnt,vol)={rv:+.3f}, corr(sgn,ret)={rs:+.3f}")

print("\n=== 6. CHECK NEWS-TO-NEWS SIGNAL: news strength x sentiment across windows (pre_open/after_close/intraday) ===")
for c in cats:
    for win in ["pre_open", "intraday", "after_close"]:
        sub = n_in[(n_in["category"] == c) & (n_in["window"] == win)]
        s_sgn = sub.groupby("t_idx")["sgn"].sum().reindex(h.index, fill_value=0).values
        s_val = sub.groupby("t_idx")["val"].sum().reindex(h.index, fill_value=0).values
        if np.std(s_sgn) == 0: continue
        for tname, yser in [("r1", h["ret"]), ("r12", h["close"].shift(-11)/h["open"]-1)]:
            y = yser.values
            ok = np.isfinite(y)
            r_s = np.corrcoef(s_sgn[ok], y[ok])[0, 1]
            r_v = np.corrcoef(s_val[ok], y[ok])[0, 1]
            t_s = r_s * np.sqrt(ok.sum())
            t_v = r_v * np.sqrt(ok.sum())
            if abs(t_s) > 2.2 or abs(t_v) > 2.2:
                print(f"  {c:18s} {win:11s} -> {tname}: sgn={r_s:+.4f}({t_s:+.2f}) val={r_v:+.4f}({t_v:+.2f})")

print("\n=== 7. LIGHTGBM PROBE (strict temporal split: train 2020-2024, val 2025-2026) ===")
Xdf = pd.DataFrame(index=h.index)
Xdf["hour"] = h["hour"]
Xdf["wday"] = h["timestamp"].dt.dayofweek
Xdf["dom"] = h["timestamp"].dt.day
Xdf["month"] = h["timestamp"].dt.month
# Price lags and rolling stats (known BEFORE open of bar t, i.e., shifted by 1!)
for l in [1,2,3,4,5,6,8,10,12,18,20,22,24,36,48]:
    Xdf[f"ret_L{l}"] = h["ret"].shift(l)
for w in [2,3,4,6,8,12,24,36,48,72,120]:
    Xdf[f"cum_r_{w}"] = (h["close"].shift(1) / h["close"].shift(1+w) - 1.0)
for w in [12,24,60]:
    Xdf[f"vol_{w}"] = h["ret"].shift(1).rolling(w).std()
Xdf["prev_rng"] = ((h["high"] - h["low"]) / h["open"]).shift(1)
Xdf["prev_vol"] = h["volume_lots"].shift(1)
Xdf["prev_spr"] = h["avg_spread_usd"].shift(1)
Xdf["prev_clv"] = np.where(h["high"] > h["low"], (h["close"]-h["low"])/(h["high"]-h["low"])-0.5, 0.0)
Xdf["prev_clv"] = Xdf["prev_clv"].shift(1)
# RSI 14
delta = h["close"].shift(1).diff()
g = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
lo = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
Xdf["rsi14"] = 100 - 100 / (1 + g / lo.replace(0, np.nan))
# News tradable AT bar t (and lags 1..3 + rolling 12h sum!)
for col in feat.columns:
    Xdf[col] = feat[col]
for c in ["INVENTORIES","MACRO","PRODUCTION","ENERGY_COSTS","all","big4","oth5"]:
    Xdf[f"{c}_sgn_L1"] = feat[f"{c}_sgn"].shift(1)
    Xdf[f"{c}_sgn_L2"] = feat[f"{c}_sgn"].shift(2)
    Xdf[f"{c}_sgn_sum6"] = feat[f"{c}_sgn"].rolling(6).sum()
    Xdf[f"{c}_sgn_sum12"] = feat[f"{c}_sgn"].rolling(12).sum()
    Xdf[f"{c}_sgn_sum24"] = feat[f"{c}_sgn"].rolling(24).sum()
    Xdf[f"{c}_cnt_sum12"] = feat[f"{c}_cnt"].rolling(12).sum()
    Xdf[f"{c}_cnt_sum24"] = feat[f"{c}_cnt"].rolling(24).sum()

# Train/val split: first 70% vs last 30%
split = int(N * 0.70)
for tname, yser in [
    ("next1", h["ret"]),
    ("next3", h["close"].shift(-2) / h["open"] - 1.0),
    ("next6", h["close"].shift(-5) / h["open"] - 1.0),
    ("next12", h["close"].shift(-11) / h["open"] - 1.0),
    ("next24", h["close"].shift(-23) / h["open"] - 1.0),
]:
    y = yser.values
    ok_tr = np.arange(N) < split
    ok_tr &= (np.arange(N) >= 130) & np.isfinite(y)
    ok_va = np.arange(N) >= split
    ok_va &= np.isfinite(y)
    m = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100,
        subsample=0.8, colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1
    )
    m.fit(Xdf[ok_tr], y[ok_tr], eval_set=[(Xdf[ok_va], y[ok_va])], callbacks=[lgb.early_stopping(30, verbose=False)])
    p_va = m.predict(Xdf[ok_va])
    rho = np.corrcoef(p_va, y[ok_va])[0, 1]
    r2 = 1 - np.mean((y[ok_va] - p_va)**2) / np.var(y[ok_va])
    imp = pd.Series(m.feature_importances_, index=Xdf.columns).sort_values(ascending=False).head(15)
    print(f"\n  Target {tname}: val corr={rho:+.4f}, val R2={r2:+.5f}, best_iter={m.best_iteration_}")
    print("    Top features:", dict(imp))
    # Also test NEWS ONLY!
    news_cols = [col for col in Xdf.columns if any(k in col for k in cats + ["all_","big4_","oth5_","pre_open","intraday","after_close"])]
    mn = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100,
        subsample=0.8, colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1
    )
    mn.fit(Xdf.loc[ok_tr, news_cols], y[ok_tr], eval_set=[(Xdf.loc[ok_va, news_cols], y[ok_va])], callbacks=[lgb.early_stopping(30, verbose=False)])
    pn = mn.predict(Xdf.loc[ok_va, news_cols])
    rhon = np.corrcoef(pn, y[ok_va])[0, 1]
    r2n = 1 - np.mean((y[ok_va] - pn)**2) / np.var(y[ok_va])
    impn = pd.Series(mn.feature_importances_, index=news_cols).sort_values(ascending=False).head(10)
    print(f"  NEWS-ONLY {tname}: val corr={rhon:+.4f}, val R2={r2n:+.5f}, best_iter={mn.best_iteration_}")
    print("    Top news features:", dict(impn))
