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
h["qtr"] = h["year"].astype(str) + "Q" + ((h["timestamp"].dt.month - 1) // 3 + 1).astype(str)
h["bar_idx"] = np.arange(len(h))
ts_to_idx = dict(zip(h["timestamp"], h["bar_idx"]))
n["t_idx"] = n["tradable_from_bar"].map(ts_to_idx)
n_in = n.dropna(subset=["t_idx"]).copy()
n_in["t_idx"] = n_in["t_idx"].astype(int)
n_in["sgn"] = np.where(n_in["sentiment"] == "positive", 1.0, -1.0)
n_in["pos"] = (n_in["sentiment"] == "positive").astype(float)
n_in["neg"] = (n_in["sentiment"] == "negative").astype(float)
n_in["val"] = n_in["sgn"] * n_in["strength"]

d_idx = h.index[h["hour"] == 8].values
dates = h.loc[d_idx, "date"].values
n_days = len(d_idx)
idx_to_day = {}
for d_i, bi in enumerate(d_idx):
    for j in range(12):
        idx_to_day[bi + j] = d_i
n_in["d"] = n_in["t_idx"].map(idx_to_day)

print("=== 1. REVERSE-ENGINEER PLANTED BUNDLES PER DAY (tradable on day d!) ===")
# For each category, count (after_close_pos, after_close_neg, pre_open_pos, pre_open_neg, intraday_pos, intraday_neg) on day d!
b4 = ["INVENTORIES", "MACRO", "PRODUCTION", "ENERGY_COSTS"]
bundle = {}
for c in b4:
    sub = n_in[n_in["category"] == c]
    cols = {}
    for w in ["after_close", "pre_open", "intraday"]:
        sw = sub[sub["window"] == w]
        cols[f"{w[:3]}_p"] = sw.groupby("d")["pos"].sum().reindex(range(n_days), fill_value=0).astype(int).values
        cols[f"{w[:3]}_n"] = sw.groupby("d")["neg"].sum().reindex(range(n_days), fill_value=0).astype(int).astype(int).values
        cols[f"{w[:3]}_c"] = cols[f"{w[:3]}_p"] + cols[f"{w[:3]}_n"]
    df_c = pd.DataFrame(cols)
    bundle[c] = df_c
    print(f"\n--- {c} ---")
    print("Corr matrix (*100) across (aft_p, aft_n, pre_p, pre_n, int_p, int_n):")
    print((df_c[["aft_p","aft_n","pre_p","pre_n","int_p","int_n"]].corr() * 100).round(1).to_string())
    # Check when aft_n==0 vs aft_n>=1 (for INV/MAC) or pre_p==0 vs >=1 (for PRO)
    print("Exact most common (aft_p,aft_n,pre_p,pre_n,int_p,int_n) tuples:")
    print(df_c[["aft_p","aft_n","pre_p","pre_n","int_p","int_n"]].value_counts().head(10).to_string())
    print("Means:", df_c.mean().round(3).to_dict())
    print("Check P(all 3 windows have >=1):", ((df_c["aft_c"]>0) & (df_c["pre_c"]>0) & (df_c["int_c"]>0)).mean().round(3))
    print("P(aft_c==0):", (df_c["aft_c"]==0).mean().round(3), "P(pre_c==0):", (df_c["pre_c"]==0).mean().round(3), "P(int_c==0):", (df_c["int_c"]==0).mean().round(3))
    print("P(aft_c==0 & pre_c==0):", ((df_c["aft_c"]==0)&(df_c["pre_c"]==0)).mean().round(3))
    print("P(aft_c==0 & int_c==0):", ((df_c["aft_c"]==0)&(df_c["int_c"]==0)).mean().round(3))
    print("P(pre_c==0 & int_c==0):", ((df_c["pre_c"]==0)&(df_c["int_c"]==0)).mean().round(3))

print("\n=== 2. QUARTERLY TIMELINE OF ALL KEY SIGNALS (2021Q1 .. 2026Q4) ===")
day_df = pd.DataFrame({
    "date": dates,
    "year": h.loc[d_idx, "year"].values,
    "qtr": h.loc[d_idx, "qtr"].values,
    "r08": h["ret"].values[d_idx],
    "r09_19": h["close"].values[d_idx + 11] / h["open"].values[d_idx + 1] - 1.0,
    "rday": h["close"].values[d_idx + 11] / h["open"].values[d_idx] - 1.0,
})
for c in b4:
    df_c = bundle[c]
    day_df[f"{c[:3]}_aft_s"] = df_c["aft_p"] - df_c["aft_n"]
    day_df[f"{c[:3]}_pre_s"] = df_c["pre_p"] - df_c["pre_n"]
    day_df[f"{c[:3]}_int_s"] = df_c["int_p"] - df_c["int_n"]
    day_df[f"{c[:3]}_08_s"] = day_df[f"{c[:3]}_aft_s"] + day_df[f"{c[:3]}_pre_s"]
    day_df[f"{c[:3]}_08_c"] = df_c["aft_c"] + df_c["pre_c"]
    day_df[f"{c[:3]}_aft_p"] = df_c["aft_p"]
    day_df[f"{c[:3]}_aft_n"] = df_c["aft_n"]
    day_df[f"{c[:3]}_pre_p"] = df_c["pre_p"]
    day_df[f"{c[:3]}_pre_n"] = df_c["pre_n"]
    day_df[f"{c[:3]}_int_p"] = df_c["int_p"]
    day_df[f"{c[:3]}_int_n"] = df_c["int_n"]

# Compute hourly momentum AC1 and p6->r1 per quarter
q_mom = {}
q_std = {}
for q, g in h.groupby("qtr"):
    r = g["ret"].values
    p6 = pd.Series(r).rolling(6).sum().shift(1).values
    ok = np.isfinite(p6)
    q_mom[q] = np.corrcoef(p6[ok], r[ok])[0, 1]
    q_std[q] = r.std() * 1e4

print(f"{'qtr':6s} {'n':3s} {'hstd':5s} {'dstd':5s} {'p6>r1':6s} {'INV>r8':6s} {'INV>d':6s} {'MAC>d':6s} {'PROa>d':6s} {'ENEp>d':6s} {'I_cnt':6s} {'M_cnt':6s} {'P_cnt':6s}")
for q, g in day_df.groupby("qtr"):
    if len(g) < 30: continue
    def cr(a, b):
        return np.corrcoef(g[a], g[b])[0, 1] if g[a].std() > 0 else 0
    print(f"{q:6s} {len(g):3d} {q_std[q]:5.1f} {g['rday'].std()*1e4:5.1f} {q_mom[q]:+.3f} "
          f"{cr('INV_08_s','r08'):+.3f} {cr('INV_08_s','rday'):+.3f} {cr('MAC_08_s','rday'):+.3f} "
          f"{cr('PRO_aft_s','rday'):+.3f} {cr('ENE_pre_s','rday'):+.3f} "
          f"{g['INV_08_c'].mean():5.2f} {g['MAC_08_c'].mean():5.2f} {g['PRO_08_c'].mean():5.2f}")

print("\n=== 3. DECOMPOSE NEWS INTO: PLANTED-BUNDLE PRESENT vs EXTRA (BACKGROUND) HEADLINES ===")
# Check if regression on ALL 6 counts (aft_p, aft_n, pre_p, pre_n, int_p, int_n) + indicator(bundle) reveals the TRUE mechanism!
# First check if INV/MAC/PRO/ENE counts predict ret_day in 2021-2024 vs 2025-2026!
for period, mask in [("2021-2024", day_df["year"] <= 2024), ("2025-2026", day_df["year"] >= 2025), ("ALL", np.ones(n_days, bool))]:
    g = day_df[mask]
    print(f"\n--- OLS: rday (bps) ~ all pre-08:00 (aft_p, aft_n, pre_p, pre_n) for {period} (n={len(g)}) ---")
    cols = [f"{c[:3]}_{w}_{s}" for c in b4 for w in ["aft","pre"] for s in ["p","n"]]
    X = np.column_stack([np.ones(len(g))] + [g[col].values for col in cols])
    y = g["rday"].values * 1e4
    b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    s2 = np.sum(res**2) / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    t = b / se
    r2 = 1 - np.var(res) / np.var(y)
    print(f"  R2={r2:.4f}, intercept={b[0]:+.1f}({t[0]:+.1f})")
    for i, col in enumerate(cols, 1):
        print(f"    {col:12s}: {b[i]:+6.1f} bps (t={t[i]:+5.2f})")

print("\n--- ALSO CHECK: r08 vs r09_19 vs r14_19 for ALL ---")
for tgt_name, y_all in [
    ("r08", day_df["r08"].values * 1e4),
    ("r09_13", (h["close"].values[d_idx + 5] / h["open"].values[d_idx + 1] - 1.0) * 1e4),
    ("r14_19", (h["close"].values[d_idx + 11] / h["open"].values[d_idx + 6] - 1.0) * 1e4),
    ("rday", day_df["rday"].values * 1e4),
    ("r_next_day", np.append(day_df["rday"].values[1:], np.nan) * 1e4),
]:
    ok = np.isfinite(y_all) & (day_df["year"].values >= 2021)
    g = day_df[ok]
    cols = [f"{c[:3]}_{w}_{s}" for c in b4 for w in ["aft","pre"] for s in ["p","n"]]
    X = np.column_stack([np.ones(len(g))] + [g[col].values for col in cols])
    y = y_all[ok]
    b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    se = np.sqrt(np.diag(np.sum(res**2)/(len(y)-X.shape[1]) * np.linalg.inv(X.T @ X)))
    t = b / se
    r2 = 1 - np.var(res) / np.var(y)
    sig_str = " ".join(f"{col}:{b[i]:+.1f}({t[i]:+.1f})" for i, col in enumerate(cols, 1) if abs(t[i]) > 1.8)
    print(f"  {tgt_name:10s} R2={r2:.4f}: {sig_str}")

print("\n=== 4. CHECK *WHOLE* 2025-2026 PERIOD: IS THERE A *NEW* OR *DIFFERENT* SIGNAL?! ===")
# Re-run correlations of ALL 9 categories, ALL windows, ALL hours, ALL lags, specifically in 2025-2026!
m25 = h["year"].values >= 2025
# Also check exact breakdown of 2025-2026 hourly AC, daily AC, calendar, and news
for c in sorted(n_in["category"].unique()):
    for w in ["after_close", "pre_open", "intraday"]:
        sub = n_in[(n_in["category"] == c) & (n_in["window"] == w)]
        s = sub.groupby("t_idx")["sgn"].sum().reindex(range(len(h)), fill_value=0).values
        v = sub.groupby("t_idx")["val"].sum().reindex(range(len(h)), fill_value=0).values
        cnt = sub.groupby("t_idx").size().reindex(range(len(h)), fill_value=0).values
        for fh in [1, 3, 6, 12, 24]:
            fwd = pd.Series(h["close"].values).shift(-(fh-1)).values / h["open"].values - 1.0
            ok = m25 & np.isfinite(fwd)
            if np.std(s[ok]) == 0: continue
            r_s = np.corrcoef(s[ok], fwd[ok])[0, 1]
            t_s = r_s * np.sqrt(ok.sum())
            if abs(t_s) > 2.4:
                print(f"  2025-26 {c:17s} {w:11s} sgn -> f{fh:2d}: r={r_s:+.4f} (t={t_s:+.2f})")
            r_c = np.corrcoef(cnt[ok], fwd[ok])[0, 1]
            t_c = r_c * np.sqrt(ok.sum())
            if abs(t_c) > 2.4:
                print(f"  2025-26 {c:17s} {w:11s} cnt -> f{fh:2d}: r={r_c:+.4f} (t={t_c:+.2f})")

print("\n=== 5. CHECK IF `pos` AND `neg` OF PLANTED BUNDLES IN 2021-2024 vs 2025-2026 DIFFER ===")
# Wait! Look at exact counts: when aft_n==0 vs >=1 for INV/MAC, and pre_p==0 vs >=1 for PRO!
for c, col_k, label in [
    ("INVENTORIES", "INV_aft_n", "INV aft_n==0 vs >=1"),
    ("MACRO", "MAC_aft_n", "MAC aft_n==0 vs >=1"),
    ("PRODUCTION", "PRO_pre_p", "PRO pre_p==0 vs >=1"),
    ("INVENTORIES", "INV_pre_p", "INV pre_p==0 vs >=1"),
    ("MACRO", "MAC_pre_p", "MAC pre_p==0 vs >=1"),
    ("PRODUCTION", "PRO_aft_n", "PRO aft_n==0 vs >=1"),
]:
    for period, mask in [("2021-24", day_df["year"]<=2024), ("2025-26", day_df["year"]>=2025)]:
        g = day_df[mask]
        m0 = g[col_k] == 0
        print(f"  {period} {label:20s}: k=0 n={m0.sum():3d} r08={g.loc[m0,'r08'].mean()*1e4:+5.1f} rday={g.loc[m0,'rday'].mean()*1e4:+6.1f} | k>=1 n={(~m0).sum():3d} r08={g.loc[~m0,'r08'].mean()*1e4:+5.1f} rday={g.loc[~m0,'rday'].mean()*1e4:+6.1f}")
    # check k==2
    g = day_df[day_df["year"]<=2024]
    m2 = g[col_k] >= 2
    if m2.sum() > 5:
        print(f"  2021-24 {label:20s}: k>=2 n={m2.sum():3d} r08={g.loc[m2,'r08'].mean()*1e4:+5.1f} rday={g.loc[m2,'rday'].mean()*1e4:+6.1f}")

print("\n=== 6. CHECK DAY-LEVEL NON-LINEARITY: TOTAL `pos`/`neg` OF EACH CATEGORY OVER 24h (incl. previous intraday!) ===")
# WAIT! Earlier NEWS-ONLY LightGBM used `rolling(24)` sum of MACRO_cnt, oth5_cnt, MACRO_sgn, INVENTORIES_cnt!
# Check correlation of rolling 12h & 24h sums in 2021-2024 AND 2025-2026!
feat_bar = {}
for c in sorted(n_in["category"].unique()):
    sub = n_in[n_in["category"] == c]
    feat_bar[f"{c}_cnt"] = sub.groupby("t_idx").size().reindex(range(len(h)), fill_value=0).values
    feat_bar[f"{c}_sgn"] = sub.groupby("t_idx")["sgn"].sum().reindex(range(len(h)), fill_value=0).values
    feat_bar[f"{c}_pos"] = sub.groupby("t_idx")["pos"].sum().reindex(range(len(h)), fill_value=0).values
    feat_bar[f"{c}_neg"] = sub.groupby("t_idx")["neg"].sum().reindex(range(len(h)), fill_value=0).values
fb = pd.DataFrame(feat_bar)
oth5 = [c for c in sorted(n_in["category"].unique()) if c not in b4]
fb["oth5_cnt"] = fb[[f"{c}_cnt" for c in oth5]].sum(axis=1)
fb["oth5_sgn"] = fb[[f"{c}_sgn" for c in oth5]].sum(axis=1)
fb["all_sgn"] = fb[[f"{c}_sgn" for c in sorted(n_in["category"].unique())]].sum(axis=1)
fb["all_cnt"] = fb[[f"{c}_cnt" for c in sorted(n_in["category"].unique())]].sum(axis=1)

fwd12 = (pd.Series(h["close"].values).shift(-11) / h["open"] - 1.0).values
for col in ["MACRO_cnt", "MACRO_sgn", "MACRO_neg", "MACRO_pos", "INVENTORIES_cnt", "INVENTORIES_sgn", "PRODUCTION_cnt", "PRODUCTION_sgn", "ENERGY_COSTS_cnt", "ENERGY_COSTS_sgn", "oth5_cnt", "oth5_sgn", "all_sgn", "all_cnt"]:
    r12 = fb[col].rolling(12).sum().values
    r24 = fb[col].rolling(24).sum().values
    row = []
    for lbl, m in [("21-24", (h["year"].values<=2024)), ("25-26", (h["year"].values>=2025))]:
        ok = m & np.isfinite(r24) & np.isfinite(fwd12)
        c12 = np.corrcoef(r12[ok], fwd12[ok])[0, 1]
        c24 = np.corrcoef(r24[ok], fwd12[ok])[0, 1]
        row.append(f"{lbl}: s12={c12:+.3f} s24={c24:+.3f}")
    print(f"  {col:18s} -> fwd12: " + " | ".join(row))
