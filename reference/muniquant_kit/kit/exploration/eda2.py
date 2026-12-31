import sys, numpy as np, pandas as pd
D = sys.argv[1]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
h = pd.read_csv(D + "/prices_hourly.csv", parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
n = pd.read_csv(D + "/news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)
h["r"] = (h["close"] / h["open"] - 1) * 1e4
idx = pd.Series(np.arange(len(h)), index=h.timestamp)
n["i0"] = n.tradable_from_bar.map(idx)
print("unmapped news:", n.i0.isna().sum()); n = n.dropna(subset=["i0"]); n["i0"] = n.i0.astype(int)
r = h.r.values; N = len(r)
cs = np.concatenate([[0], np.cumsum(r)])
def fwd(i0, a, b):  # sum of r over bars i0+a .. i0+b-1
    lo = np.clip(i0 + a, 0, N); hi = np.clip(i0 + b, 0, N)
    return cs[hi] - cs[lo]
n["sgn"] = np.where(n.sentiment == "positive", 1, -1)
H = [(-1, 0), (0, 1), (1, 2), (2, 3), (3, 6), (6, 12), (12, 24), (24, 60), (0, 3), (0, 12), (0, 24), (0, 60)]
for a, b in H: n[f"f{a}_{b}"] = fwd(n.i0.values, a, b)
cols = [f"f{a}_{b}" for a, b in H]
def tstat(g): 
    g = g.dropna(); 
    return g.mean() / g.std() * np.sqrt(len(g)) if len(g) > 2 and g.std() > 0 else np.nan
def table(keys):
    g = n.groupby(keys)
    m = g[cols].mean().round(1); t = g[cols].agg(tstat).round(1); c = g.size().rename("n")
    out = pd.concat([c, m], axis=1); print(out); print("t-stats"); print(t)
print("=== category x sentiment: mean fwd ret (bps)"); table(["category", "sentiment"])
print("=== category x sentiment x window"); table(["category", "sentiment", "window"])
n["sb"] = pd.cut(n.strength, [0, .25, .5, .75, 1.0])
print("=== category x sentiment x strength bucket (f0_1, f0_3, f0_12)")
g = n.groupby(["category", "sentiment", "sb"], observed=True)
print(pd.concat([g.size().rename("n"), g[["f-1_0", "f0_1", "f0_3", "f0_12", "f0_24"]].mean().round(1), g[["f0_1", "f0_12"]].agg(tstat).round(1).add_prefix("t_")], axis=1))
n.to_pickle("news_ev.pkl"); h.to_pickle("hourly.pkl")
