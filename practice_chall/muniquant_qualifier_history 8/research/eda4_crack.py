import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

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
n_in["year"] = n_in["timestamp"].dt.year
N = len(h)
cats = sorted(n_in["category"].unique())

# Build daily frame indexed by date (using 08:00 bar)
d_idx = h.index[h["hour"] == 8].values
dates = h.loc[d_idx, "date"].values
years = h.loc[d_idx, "year"].values
n_days = len(d_idx)

# Pre-open (after_close prev + pre_open today -> tradable at 08:00 bar d_idx)
# And intraday (tradable at 09:00..19:00)
day_df = pd.DataFrame(index=np.arange(n_days))
day_df["date"] = dates
day_df["year"] = years
day_df["hy"] = [f"{y}{'H1' if dt.month <= 6 else 'H2'}" for y, dt in zip(years, dates)]
day_df["dow"] = pd.to_datetime(dates).dayofweek
for j in range(12):
    day_df[f"r{j}"] = h["ret"].values[d_idx + j]
day_df["ret_08"] = day_df["r0"]
day_df["ret_09_19"] = h["close"].values[d_idx + 11] / h["open"].values[d_idx + 1] - 1.0
day_df["ret_day"] = h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0
day_df["ret_next_day"] = np.append(day_df["ret_day"].values[1:], np.nan)
day_df["ret_2d"] = np.append(h["close"].values[d_idx[1:] + 11] / h["open"].values[d_idx[:-1]] - 1.0, np.nan)
day_df["ret_prev_day"] = np.insert(day_df["ret_day"].values[:-1], 0, np.nan)

# Map news at bar 08:00 (after_close + pre_open) separately by window!
n_08 = n_in[n_in["t_idx"].isin(d_idx)].copy()
idx_to_day = {idx: i for i, idx in enumerate(d_idx)}
n_08["d"] = n_08["t_idx"].map(idx_to_day)

for c in cats:
    for w in ["after_close", "pre_open", "all"]:
        sub = n_08[n_08["category"] == c] if w == "all" else n_08[(n_08["category"] == c) & (n_08["window"] == w)]
        day_df[f"{c}_{w}_pos"] = sub.groupby("d")["pos"].sum().reindex(range(n_days), fill_value=0).values
        day_df[f"{c}_{w}_neg"] = sub.groupby("d")["neg"].sum().reindex(range(n_days), fill_value=0).values
        day_df[f"{c}_{w}_cnt"] = sub.groupby("d").size().reindex(range(n_days), fill_value=0).values
        day_df[f"{c}_{w}_sgn"] = sub.groupby("d")["sgn"].sum().reindex(range(n_days), fill_value=0).values
        day_df[f"{c}_{w}_val"] = sub.groupby("d")["val"].sum().reindex(range(n_days), fill_value=0).values

print("=== 1. PRE-08:00 BIG4 NEWS -> EACH HOUR r0..r11 OF DAY (corr, t-stat) ===")
for c in ["INVENTORIES", "MACRO", "PRODUCTION", "ENERGY_COSTS"]:
    for w in ["after_close", "pre_open", "all"]:
        x = day_df[f"{c}_{w}_sgn"].values
        parts = []
        for j in range(12):
            y = day_df[f"r{j}"].values
            rho = np.corrcoef(x, y)[0, 1]
            t = rho * np.sqrt(n_days)
            parts.append(f"{8+j:02d}:{rho:+.3f}({t:+.1f})")
        r_day = np.corrcoef(x, day_df["ret_day"].values)[0, 1]
        print(f"{c[:4]} {w:11s} [day:{r_day:+.3f}({r_day*np.sqrt(n_days):+.1f})] " + " ".join(parts))

print("\n=== 2. YEAR-BY-YEAR: PRE-08:00 NEWS -> ret_day AND ret_08 AND ret_09_19 ===")
for col, tgt in [
    ("INVENTORIES_all_sgn", "ret_day"),
    ("INVENTORIES_all_sgn", "ret_08"),
    ("INVENTORIES_all_neg", "ret_day"),
    ("MACRO_all_sgn", "ret_day"),
    ("MACRO_all_sgn", "ret_09_19"),
    ("PRODUCTION_all_sgn", "ret_day"),
    ("PRODUCTION_all_sgn", "ret_09_19"),
    ("PRODUCTION_all_pos", "ret_09_19"),
    ("ENERGY_COSTS_all_sgn", "ret_day"),
    ("ENERGY_COSTS_pre_open_sgn", "ret_day"),
    ("INVENTORIES_pre_open_sgn", "ret_day"),
    ("MACRO_pre_open_sgn", "ret_day"),
    ("PRODUCTION_after_close_sgn", "ret_day"),
]:
    row = []
    for yr in range(2021, 2027):
        g = day_df[day_df["year"] == yr]
        rho = np.corrcoef(g[col], g[tgt])[0, 1]
        t = rho * np.sqrt(len(g))
        row.append(f"{yr}:{rho:+.3f}({t:+.1f})")
    print(f"{col:28s}->{tgt:9s}: " + " ".join(row))

print("\n=== 3. YEAR-BY-YEAR: CHECK RETURN MEAN BY EXACT COUNTS (pos, neg) FOR INV/MAC/PRO/ENE AT 08:00 ===")
for c in ["INVENTORIES", "MACRO", "PRODUCTION", "ENERGY_COSTS"]:
    print(f"\n--- {c} pre-08:00 (pos, neg) -> mean ret_day bps (count) ---")
    p = day_df[f"{c}_all_pos"].astype(int)
    ng = day_df[f"{c}_all_neg"].astype(int)
    piv_m = day_df.pivot_table(index=p, columns=ng, values="ret_day", aggfunc=lambda x: x.mean()*1e4)
    piv_c = day_df.pivot_table(index=p, columns=ng, values="ret_day", aggfunc="count")
    print("Mean bps (ret_day):")
    print(piv_m.round(1).to_string())
    print("Counts:")
    print(piv_c.fillna(0).astype(int).to_string())
    print(f"--- {c} pre-08:00 sgn value -> mean ret_day bps, ret_08, ret_09_19, count ---")
    g = day_df.groupby(day_df[f"{c}_all_sgn"].astype(int)).agg(
        n=("ret_day","count"),
        r08=("ret_08", lambda x: x.mean()*1e4),
        r09_19=("ret_09_19", lambda x: x.mean()*1e4),
        rday=("ret_day", lambda x: x.mean()*1e4),
        sday=("ret_day", lambda x: x.std()*1e4),
        rnday=("ret_next_day", lambda x: x.mean()*1e4),
    )
    print(g.round(1).to_string())

print("\n=== 4. CHECK EXACT DAY-TYPE / JOINT DISTRIBUTION OF PRE-08:00 (INV, MAC, PRO, ENE) ===")
# Wait: check correlation between INV, MAC, PRO, ENE counts AND sentiments AT 08:00!
b4 = ["INVENTORIES", "MACRO", "PRODUCTION", "ENERGY_COSTS"]
print("Pre-08:00 count corr (*100):")
print((day_df[[f"{c}_all_cnt" for c in b4]].corr() * 100).round(1))
print("Pre-08:00 sgn corr (*100):")
print((day_df[[f"{c}_all_sgn" for c in b4]].corr() * 100).round(1))
print("Pre-08:00 pos rate by window:")
for c in b4:
    for w in ["after_close", "pre_open"]:
        tot = day_df[f"{c}_{w}_cnt"].sum()
        pos = day_df[f"{c}_{w}_pos"].sum()
        print(f"  {c:13s} {w:11s}: cnt/day={tot/n_days:.3f} pos_rate={pos/tot:.3f}")
print("\nPre-08:00 count distribution:")
for c in b4:
    print(f"  {c:13s} after_close: {day_df[f'{c}_after_close_cnt'].value_counts().sort_index().to_dict()}")
    print(f"  {c:13s} pre_open   : {day_df[f'{c}_pre_open_cnt'].value_counts().sort_index().to_dict()}")

print("\n=== 5. CHECK COMBINATION OF (INV_sgn, MAC_sgn, PRO_sgn, ENE_sgn) SIGN -> ret_day ===")
combo = (
    np.sign(day_df["INVENTORIES_all_sgn"]).map({-1:"I-", 0:"I0", 1:"I+"}) + " " +
    np.sign(day_df["MACRO_all_sgn"]).map({-1:"M-", 0:"M0", 1:"M+"}) + " " +
    np.sign(day_df["PRODUCTION_all_sgn"]).map({-1:"P-", 0:"P0", 1:"P+"})
)
day_df["combo"] = combo
gc = day_df.groupby("combo").agg(
    n=("ret_day","count"),
    r08=("ret_08", lambda x: x.mean()*1e4),
    r09_19=("ret_09_19", lambda x: x.mean()*1e4),
    rday=("ret_day", lambda x: x.mean()*1e4),
    t=("ret_day", lambda x: x.mean()/x.std()*np.sqrt(len(x)) if len(x)>2 and x.std()>0 else 0),
    r2d=("ret_2d", lambda x: x.mean()*1e4),
    std=("ret_day", lambda x: x.std()*1e4),
).sort_values("rday")
print(gc.round(1).to_string())

print("\n=== 6. CHECK BY YEAR: HALF-YEARLY CORR OF (PRO - MAC + INV) AND INDIVIDUALS ===")
day_df["imp_score"] = (
    day_df["PRODUCTION_all_sgn"] - day_df["MACRO_all_sgn"] + day_df["INVENTORIES_all_sgn"]
)
for hy, g in day_df.groupby("hy"):
    if len(g) < 50: continue
    r_i = np.corrcoef(g["INVENTORIES_all_sgn"], g["ret_day"])[0, 1]
    r_m = np.corrcoef(g["MACRO_all_sgn"], g["ret_day"])[0, 1]
    r_p = np.corrcoef(g["PRODUCTION_all_sgn"], g["ret_day"])[0, 1]
    r_e = np.corrcoef(g["ENERGY_COSTS_all_sgn"], g["ret_day"])[0, 1]
    r_c = np.corrcoef(g["imp_score"], g["ret_day"])[0, 1]
    r_d = g["ret_day"].std() * 1e4
    print(f"  {hy}: n={len(g):3d} std={r_d:5.1f} I={r_i:+.3f} M={r_m:+.3f} P={r_p:+.3f} E={r_e:+.3f} | comb={r_c:+.3f} (t={r_c*np.sqrt(len(g)):+.2f})")

print("\n=== 7. CHECK VOLUME vs NEWS COUNT MYSTERY ===")
bar_cnt = n_in.groupby("t_idx").size().reindex(range(N), fill_value=0).values
vol = h["volume_lots"].values
spr = h["avg_spread_usd"].values
for lag in [-3, -2, -1, 0, 1, 2, 3]:
    # corr(bar_cnt[t], vol[t+lag]) excluding hour 8
    idxs = np.where((h["hour"].values != 8) & (np.arange(N) + lag >= 0) & (np.arange(N) + lag < N))[0]
    cv = np.corrcoef(bar_cnt[idxs], vol[idxs + lag])[0, 1]
    cs = np.corrcoef(bar_cnt[idxs], spr[idxs + lag])[0, 1]
    cr = np.corrcoef(bar_cnt[idxs], np.abs(h["ret"].values[idxs + lag]))[0, 1]
    print(f"  lag {lag:+d}: corr(cnt[t], vol[t+lag])={cv:+.4f}, corr(cnt, spr)={cs:+.4f}, corr(cnt, |ret|)={cr:+.4f}")

# Check within hour==10: vol distribution when bar_cnt == 0, 1, 2, 3!
print("\nWithin hour==10, stats by bar_cnt:")
m10 = h["hour"].values == 10
df10 = pd.DataFrame({"cnt": bar_cnt[m10], "vol": vol[m10], "spr": spr[m10], "ret": h["ret"].values[m10]*1e4, "aret": np.abs(h["ret"].values[m10])*1e4, "rng": ((h["high"]-h["low"])/h["open"]).values[m10]*1e4})
print(df10.groupby("cnt").agg(["count","mean","std"]).round(2).to_string())

print("\n=== 8. CHECK INTRADAY NEWS COUNTS (BY HOUR) vs RETURNS & NEXT-DAY RETURNS ===")
n_intra = n_in[n_in["window"] == "intraday"].copy()
n_intra["day_idx"] = n_intra["timestamp"].dt.date
for c in b4:
    sub = n_intra[n_intra["category"] == c]
    d_pos = sub.groupby("day_idx")["pos"].sum().reindex(dates, fill_value=0).values
    d_neg = sub.groupby("day_idx")["neg"].sum().reindex(dates, fill_value=0).values
    d_cnt = d_pos + d_neg
    d_sgn = d_pos - d_neg
    print(f"  INTRADAY {c:13s}: cnt/d={d_cnt.mean():.2f}, pos_r={d_pos.sum()/d_cnt.sum():.3f} | corr(sgn, ret_day)={np.corrcoef(d_sgn, day_df['ret_day'])[0,1]:+.3f}, corr(sgn, ret_next_day)={np.corrcoef(d_sgn[:-1], day_df['ret_next_day'][:-1])[0,1]:+.3f}, corr(sgn, ret_08_next)={np.corrcoef(d_sgn[:-1], day_df['ret_08'].values[1:])[0,1]:+.3f}")

print("\n=== 9. CHECK ALL 9 CATEGORIES: DISTRIBUTION BY WINDOW & NEXT-DAY EFFECT (does a DAY's news predict NEXT day?) ===")
for c in cats:
    sub = n_in[n_in["category"] == c]
    # all news published on calendar date d (timestamp date, NOT tradable)
    dt_pub = sub["timestamp"].dt.date
    s_sgn = sub.groupby(dt_pub)["sgn"].sum().reindex(dates, fill_value=0).values
    r_same = np.corrcoef(s_sgn, day_df["ret_day"])[0, 1]
    r_next = np.corrcoef(s_sgn[:-1], day_df["ret_next_day"].values[:-1])[0, 1]
    r_next2 = np.corrcoef(s_sgn[:-2], day_df["ret_day"].values[2:])[0, 1]
    print(f"  PUB {c:18s}: same={r_same:+.3f}({r_same*np.sqrt(n_days):+.1f}) next1={r_next:+.3f}({r_next*np.sqrt(n_days):+.1f}) next2={r_next2:+.3f}({r_next2*np.sqrt(n_days):+.1f})")
