"""Deep DEV-only probe of Challenge 4 regimes, momentum, and headline-linking hypotheses.
Strictly uses ONLY first 16,752 hourly bars (1,396 days) and corresponding news.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = (Path(__file__).resolve().parents[1] / "practice_chall/muniquant_qualifier_history 4")
DEV_N = 16752
DEV_DAYS = 1396

h = pd.read_csv(DATA_DIR / "prices_hourly.csv", nrows=DEV_N, parse_dates=["timestamp", "bar_end"])
d = pd.read_csv(DATA_DIR / "prices_daily.csv", nrows=DEV_DAYS, parse_dates=["date"])
last_dev_ts = h["timestamp"].iloc[-1]
last_dev_end = h["bar_end"].iloc[-1]
n_raw = pd.read_csv(DATA_DIR / "news.csv", parse_dates=["timestamp", "tradable_from_bar"])
n = n_raw[(n_raw["tradable_from_bar"] <= last_dev_ts) & (n_raw["timestamp"] <= last_dev_end)].copy()
del n_raw

bar_ts_to_idx = {ts: i for i, ts in enumerate(h["timestamp"])}
n["bar_idx"] = n["tradable_from_bar"].map(bar_ts_to_idx).astype(int)
n["day_idx"] = n["bar_idx"] // 12
n["sgn"] = np.where(n["sentiment"] == "positive", 1.0, -1.0)
n["wsgn"] = n["sgn"] * n["strength"]
n["year"] = n["tradable_from_bar"].dt.year

h["year"] = h["timestamp"].dt.year
h["hour"] = h["timestamp"].dt.hour
h["day_idx"] = np.arange(DEV_N) // 12
d["year"] = d["date"].dt.year
d["day_idx"] = np.arange(DEV_DAYS)
d["ret_bp"] = (d["close"] / d["open"] - 1.0) * 1e4
d["ret_08_bp"] = (h["close"].values[::12] / h["open"].values[::12] - 1.0) * 1e4
d["ret_09_19_bp"] = (h["close"].values[11::12] / h["open"].values[1::12] - 1.0) * 1e4
d["ret_08_10_bp"] = (h["close"].values[2::12] / h["open"].values[::12] - 1.0) * 1e4
d["ret_11_19_bp"] = (h["close"].values[11::12] / h["open"].values[3::12] - 1.0) * 1e4

# 1. Yearly stability of day-level dominant news -> day return (08:00..20:00)
print("=== 1. YEARLY STABILITY: (CAT, WIN) SIGNED SUM -> DAY RET (08..20) CORR ===")
key_pairs = [
    ("ENERGY_COSTS", "pre_open"),
    ("ENERGY_COSTS", "after_close"),
    ("ENERGY_COSTS", "intraday"),
    ("SUPPLY_DISRUPTION", "after_close"),
    ("SUPPLY_DISRUPTION", "pre_open"),
    ("SUPPLY_DISRUPTION", "intraday"),
    ("INVENTORIES", "pre_open"),
    ("INVENTORIES", "after_close"),
    ("INVENTORIES", "intraday"),
    ("PHYSICAL_DEMAND", "pre_open"),
    ("TRADE_POLICY", "after_close"),
    ("ANALYST_RESEARCH", "pre_open"),
    ("ANALYST_RESEARCH", "after_close"),
    ("GEOPOLITICS", "pre_open"),
]
day_mat = {}
for cat, win in key_pairs:
    s = n[(n["category"] == cat) & (n["window"] == win)].groupby("day_idx")["sgn"].sum().reindex(range(DEV_DAYS), fill_value=0.0).values
    s_w = n[(n["category"] == cat) & (n["window"] == win)].groupby("day_idx")["wsgn"].sum().reindex(range(DEV_DAYS), fill_value=0.0).values
    day_mat[(cat, win)] = s
    # compare vs r_d0, r_08, r_09_19
    yrs = []
    for yr in range(2021, 2027):
        m = (d["year"].values == yr)
        c_yr = np.corrcoef(s[m], d["ret_bp"].values[m])[0, 1] if s[m].std() > 0 else np.nan
        yrs.append(f"{yr}:{c_yr:+.2f}")
    c_all = np.corrcoef(s, d["ret_bp"].values)[0, 1]
    c_w = np.corrcoef(s_w, d["ret_bp"].values)[0, 1]
    c_08 = np.corrcoef(s, d["ret_08_bp"].values)[0, 1]
    c_09 = np.corrcoef(s, d["ret_09_19_bp"].values)[0, 1]
    print(f"  {cat:17s} {win:11s} | all={c_all:+.3f}(w={c_w:+.3f}) r08={c_08:+.3f} r09-19={c_09:+.3f} | " + " ".join(yrs))

# 2. RARE-FLAG EVENTS CHECK (day level, tradable at 08:00 open)
print("\n=== 2. RARE SENTIMENT EVENTS (YEAR-BY-YEAR DAY RET, bp) ===")
rare_specs = [
    ("ac_ENE_neg", "ENERGY_COSTS", "after_close", -1),
    ("po_SUP_neg", "SUPPLY_DISRUPTION", "pre_open", -1),
    ("ac_INV_pos", "INVENTORIES", "after_close", +1),
    ("int_ENE_neg", "ENERGY_COSTS", "intraday", -1),
    ("int_SUP_neg", "SUPPLY_DISRUPTION", "intraday", -1),
    ("int_INV_pos", "INVENTORIES", "intraday", +1),
]
for name, cat, win, sg in rare_specs:
    sub = n[(n["category"] == cat) & (n["window"] == win) & (n["sgn"] == sg)]
    # day-level presence (for intraday, use forward 12h from bar open!)
    if win != "intraday":
        days = sorted(sub["day_idx"].unique())
        rets = d["ret_bp"].values[days]
        yrs_d = d["year"].values[days]
        yinfo = " ".join(f"{yr}:{rets[yrs_d==yr].mean():+4.0f}({(yrs_d==yr).sum()})" for yr in range(2021, 2027) if (yrs_d == yr).sum() > 0)
        se = rets.std(ddof=1) / np.sqrt(len(rets))
        print(f"  {name:12s} n_d={len(days):3d} mean={rets.mean():+6.1f}bp(t={rets.mean()/se:+.2f}) | {yinfo}")
    else:
        bi = sub["bar_idx"].values
        valid = bi + 11 < DEV_N
        rets = (h["close"].values[bi[valid] + 11] / h["open"].values[bi[valid]] - 1) * 1e4
        yrs_b = sub["year"].values[valid]
        yinfo = " ".join(f"{yr}:{rets[yrs_b==yr].mean():+4.0f}({(yrs_b==yr).sum()})" for yr in range(2021, 2027) if (yrs_b == yr).sum() > 0)
        se = rets.std(ddof=1) / np.sqrt(len(rets))
        print(f"  {name:12s} n_e={len(rets):3d} mean12={rets.mean():+6.1f}bp(t={rets.mean()/se:+.2f}) | {yinfo}")

# 3. EXACT HOURLY MOMENTUM & OPENING CONTINUATION BY YEAR
print("\n=== 3. MOMENTUM & OPENING CONTINUATION BY YEAR ===")
c = h["close"].values
lret = np.r_[0.0, np.diff(np.log(c))]
yrs_h = h["year"].values
for lb, fwd in [(1, 1), (1, 6), (3, 3), (3, 6), (6, 6), (6, 12), (12, 12), (24, 24), (120, 120), (240, 120)]:
    p = pd.Series(lret).rolling(lb).sum().values
    f = pd.Series(lret).shift(-fwd).rolling(fwd).sum().values
    # align: at index t, p uses (t-lb+1..t), f uses (t+1..t+fwd)
    f = np.full(DEV_N, np.nan)
    f[:DEV_N - fwd] = np.log(c[fwd:] / c[:DEV_N - fwd])
    valid = ~np.isnan(p) & ~np.isnan(f)
    c_all = np.corrcoef(p[valid], f[valid])[0, 1]
    ys = []
    for yr in range(2021, 2027):
        m = valid & (yrs_h == yr)
        ys.append(f"{yr}:{np.corrcoef(p[m], f[m])[0,1]:+.3f}")
    print(f"  lb={lb:3d}->H{fwd:3d} | all={c_all:+.3f} | " + " ".join(ys))

# 08:00 -> 09:00..19:00 and 08:00..10:00 -> 11:00..19:00
print("\n=== 4. INTRADAY CONTINUATION BY YEAR ===")
for label, x, y in [
    ("r08 -> r09_19", d["ret_08_bp"].values, d["ret_09_19_bp"].values),
    ("r08_10 -> r11_19", d["ret_08_10_bp"].values, d["ret_11_19_bp"].values),
    ("r_prev_day -> r_day", d["ret_bp"].values[:-1], d["ret_bp"].values[1:]),
    ("r_prev_day -> r08", d["ret_bp"].values[:-1], d["ret_08_bp"].values[1:]),
]:
    yy = d["year"].values if len(x) == DEV_DAYS else d["year"].values[1:]
    c_all = np.corrcoef(x, y)[0, 1]
    ys = " ".join(f"{yr}:{np.corrcoef(x[yy==yr], y[yy==yr])[0,1]:+.2f}" for yr in range(2021, 2027))
    print(f"  {label:20s} | all={c_all:+.3f} | {ys}")

# 5. CRITICAL: IS NEWS REALLY SEPARABLE BY HOUR? CHECK 08:00 NEWS COUNT & SENTIMENT STRUCTURE!
print("\n=== 5. EXACT HEADLINE STRUCTURE FOR 08:00 (AFTER_CLOSE + PRE_OPEN) ===")
open_n = n[n["window"].isin(["after_close", "pre_open"])]
cnt_cat_win = open_n.groupby(["day_idx", "category", "window"]).size().unstack(fill_value=0)
for cat in ["ENERGY_COSTS", "SUPPLY_DISRUPTION", "INVENTORIES"]:
    ac = open_n[(open_n["category"] == cat) & (open_n["window"] == "after_close")].groupby("day_idx").size().reindex(range(DEV_DAYS), fill_value=0)
    po = open_n[(open_n["category"] == cat) & (open_n["window"] == "pre_open")].groupby("day_idx").size().reindex(range(DEV_DAYS), fill_value=0)
    print(f"  {cat:17s} ac/day: mean={ac.mean():.2f}, min={ac.min()}, max={ac.max()}, frac0={(ac==0).mean():.2f} | "
          f"po/day: mean={po.mean():.2f}, min={po.min()}, max={po.max()}, frac0={(po==0).mean():.2f}")

# Check exact conditional correlations between ENE, SUP, INV (raw pos/neg counts!)
print("\n=== 6. LINKED HEADLINES: REAL-WORLD TRIANGLE & CONTRADICTIONS (DAY OPEN->CLOSE) ===")
ene_po = day_mat[("ENERGY_COSTS", "pre_open")]
ene_ac = day_mat[("ENERGY_COSTS", "after_close")]
sup_ac = day_mat[("SUPPLY_DISRUPTION", "after_close")]
sup_po = day_mat[("SUPPLY_DISRUPTION", "pre_open")]
inv_po = day_mat[("INVENTORIES", "pre_open")]
inv_ac = day_mat[("INVENTORIES", "after_close")]
r_d = d["ret_bp"].values
yrs_d = d["year"].values

# Sign-aligned core votes (NOTE: check sign of sup_ac and inv_po empirically!)
combos = {
    "ENE_po_raw": ene_po,
    "SUP_ac_raw": sup_ac,
    "INV_po_raw": inv_po,
    "INV_ac_raw": inv_ac,
    "ENE_po - SUP_ac (spread)": ene_po - sup_ac,
    "ENE_po + SUP_ac (agree)": ene_po + sup_ac,
    "ENE_po - INV_po (tight)": ene_po - inv_po,
    "ENE_po + INV_po": ene_po + inv_po,
    "SUP_ac + INV_po": sup_ac + inv_po,
    "ENE_po - SUP_ac - INV_po": ene_po - sup_ac - inv_po,
    "ENE_po - SUP_ac + INV_ac": ene_po - sup_ac + inv_ac,
    "rare_sum (acINV+ - poSUP- - acENE-)": (
        (n[(n["category"]=="INVENTORIES")&(n["window"]=="after_close")&(n["sgn"]==1)].groupby("day_idx").size().reindex(range(DEV_DAYS),fill_value=0).values)
        - (n[(n["category"]=="SUPPLY_DISRUPTION")&(n["window"]=="pre_open")&(n["sgn"]==-1)].groupby("day_idx").size().reindex(range(DEV_DAYS),fill_value=0).values)
        - (n[(n["category"]=="ENERGY_COSTS")&(n["window"]=="after_close")&(n["sgn"]==-1)].groupby("day_idx").size().reindex(range(DEV_DAYS),fill_value=0).values)
    ),
    "rare_sum_plus (acINV+ + poSUP- + acENE-)": (
        (n[(n["category"]=="INVENTORIES")&(n["window"]=="after_close")&(n["sgn"]==1)].groupby("day_idx").size().reindex(range(DEV_DAYS),fill_value=0).values)
        + (n[(n["category"]=="SUPPLY_DISRUPTION")&(n["window"]=="pre_open")&(n["sgn"]==-1)].groupby("day_idx").size().reindex(range(DEV_DAYS),fill_value=0).values)
        + (n[(n["category"]=="ENERGY_COSTS")&(n["window"]=="after_close")&(n["sgn"]==-1)].groupby("day_idx").size().reindex(range(DEV_DAYS),fill_value=0).values)
    ),
    "rare_acINV_minus_acENE": (
        (n[(n["category"]=="INVENTORIES")&(n["window"]=="after_close")&(n["sgn"]==1)].groupby("day_idx").size().reindex(range(DEV_DAYS),fill_value=0).values)
        - (n[(n["category"]=="ENERGY_COSTS")&(n["window"]=="after_close")&(n["sgn"]==-1)].groupby("day_idx").size().reindex(range(DEV_DAYS),fill_value=0).values)
    ),
}
for name, x in combos.items():
    c_all = np.corrcoef(x, r_d)[0, 1]
    ys = " ".join(f"{yr}:{np.corrcoef(x[yrs_d==yr], r_d[yrs_d==yr])[0,1]:+.2f}" for yr in range(2021, 2027))
    # also check next day r_d[t+1]
    c_n1 = np.corrcoef(x[:-1], r_d[1:])[0, 1]
    print(f"  {name:38s} | d0={c_all:+.3f} d+1={c_n1:+.3f} | {ys}")

# Check 2x2 table of sign(ene_po) x sign(sup_ac) on r_d!
print("\n=== 7. INTERACTION TABLE: sign(ENE_po) x sign(SUP_ac) -> DAY RET (bp) ===")
for e_s, e_lbl in [(1, "ENE_po>0"), (0, "ENE_po=0"), (-1, "ENE_po<0")]:
    for s_s, s_lbl in [(1, "SUP_ac>0"), (0, "SUP_ac=0"), (-1, "SUP_ac<0")]:
        m = (np.sign(ene_po) == e_s) & (np.sign(sup_ac) == s_s)
        if m.sum() >= 20:
            print(f"  {e_lbl} & {s_lbl}: n={m.sum():3d}  mean={r_d[m].mean():+6.1f}bp  std={r_d[m].std():5.1f}bp  hit>0={(r_d[m]>0).mean()*100:4.1f}%")

# Check 2x2 table of sign(ene_po) x sign(inv_po)
print("\n=== 8. INTERACTION TABLE: sign(ENE_po) x sign(INV_po) -> DAY RET (bp) ===")
for e_s, e_lbl in [(1, "ENE_po>0"), (-1, "ENE_po<0")]:
    for i_s, i_lbl in [(1, "INV_po>0"), (-1, "INV_po<0")]:
        m = (np.sign(ene_po) == e_s) & (np.sign(inv_po) == i_s)
        if m.sum() >= 20:
            print(f"  {e_lbl} & {i_lbl}: n={m.sum():3d}  mean={r_d[m].mean():+6.1f}bp  std={r_d[m].std():5.1f}bp  hit>0={(r_d[m]>0).mean()*100:4.1f}%")

# Check 2x2 table of sign(ene_po) x sign(ene_ac_rare_neg)
print("\n=== 9. INTERACTION: ENE_ac (biased 93% pos) vs ENE_po (50/50) ===")
for a_s, a_lbl in [(1, "no ENE_ac-"), (-1, "has ENE_ac-")]:
    has_neg = (n[(n["category"]=="ENERGY_COSTS")&(n["window"]=="after_close")&(n["sgn"]==-1)].groupby("day_idx").size().reindex(range(DEV_DAYS),fill_value=0).values > 0)
    m_a = (~has_neg) if a_s == 1 else has_neg
    for e_s, e_lbl in [(1, "ENE_po>0"), (-1, "ENE_po<0")]:
        m = m_a & (np.sign(ene_po) == e_s)
        if m.sum() >= 10:
            print(f"  {a_lbl:12s} & {e_lbl}: n={m.sum():3d}  mean={r_d[m].mean():+6.1f}bp")

# Check 08:00 bar's return vs NEXT day news or SAME day news! Wait - check EXACT distribution of hourly r_k for 08:00 news
print("\n=== 10. BAR-BY-BAR PROFILE OF OPENING NEWS (bp per +1 unit of signal, OLS beta) ===")
# Fit simple OLS slope of r[day, hour] on ene_po, sup_ac, inv_po, inv_ac
X = np.column_stack([np.ones(DEV_DAYS), ene_po, sup_ac, inv_po, inv_ac])
for hr_i in range(12):
    y = (h["close"].values[hr_i::12] / h["open"].values[hr_i::12] - 1.0) * 1e4
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    print(f"  {hr_i+8:02d}:00 | ENE_po={beta[1]:+5.2f}  SUP_ac={beta[2]:+5.2f}  INV_po={beta[3]:+5.2f}  INV_ac={beta[4]:+5.2f}")

# Check INTRADAY NEWS BAR-BY-BAR! Does news arriving at hour t predict t..t+k?
print("\n=== 11. NON-LINEAR / COUNT / RATIO / INTERACTION CHECK: ENE, SUP, INV BY DAY RET DECILE ===")
# Look at exact news count by (cat, win, sgn) across positive vs negative day returns (top/bottom 10%!)
q10, q90 = np.quantile(r_d, [0.10, 0.90])
bot_d = set(np.where(r_d <= q10)[0])
top_d = set(np.where(r_d >= q90)[0])
print(f"  Day ret q10={q10:+.1f}bp (n={len(bot_d)}), q90={q90:+.1f}bp (n={len(top_d)})")
for cat in ["ENERGY_COSTS", "SUPPLY_DISRUPTION", "INVENTORIES", "PHYSICAL_DEMAND", "TRADE_POLICY", "GEOPOLITICS", "PRODUCTION", "MACRO", "ANALYST_RESEARCH"]:
    for win in ["after_close", "pre_open", "intraday"]:
        sub = n[(n["category"] == cat) & (n["window"] == win)]
        p_bot = sub[sub["day_idx"].isin(bot_d)]["sgn"].mean()
        p_top = sub[sub["day_idx"].isin(top_d)]["sgn"].mean()
        n_bot = len(sub[sub["day_idx"].isin(bot_d)]) / len(bot_d)
        n_top = len(sub[sub["day_idx"].isin(top_d)]) / len(top_d)
        if abs(p_top - p_bot) > 0.08 or abs(n_top - n_bot) > 0.25:
            print(f"  {cat:17s} {win:11s} | mean_sgn bot={p_bot:+.3f} top={p_top:+.3f} (diff={p_top-p_bot:+.3f}) | cnt/d bot={n_bot:.2f} top={n_top:.2f}")

# Check ALL 18 news headlines counts -> VOLATILITY / |r_d|!
print("\n=== 12. NEWS COUNT / DISAGREEMENT -> |DAY RET| & DAY VOLUME ===")
cnt_tot = n.groupby("day_idx").size().reindex(range(DEV_DAYS), fill_value=0).values
cnt_ac = n[n["window"]=="after_close"].groupby("day_idx").size().reindex(range(DEV_DAYS), fill_value=0).values
cnt_po = n[n["window"]=="pre_open"].groupby("day_idx").size().reindex(range(DEV_DAYS), fill_value=0).values
cnt_in = n[n["window"]=="intraday"].groupby("day_idx").size().reindex(range(DEV_DAYS), fill_value=0).values
dis_open = n[n["window"].isin(["after_close","pre_open"])].groupby("day_idx")["sgn"].apply(lambda s: 1 - abs(s.mean())).reindex(range(DEV_DAYS), fill_value=0).values
abs_rd = np.abs(r_d)
dv = d["volume_lots"].values
for nm, x in [("cnt_tot", cnt_tot), ("cnt_ac", cnt_ac), ("cnt_po", cnt_po), ("cnt_in", cnt_in), ("dis_open", dis_open),
              ("abs(ENE_po)", np.abs(ene_po)), ("abs(SUP_ac)", np.abs(sup_ac)), ("abs(INV_po)", np.abs(inv_po))]:
    print(f"  {nm:14s} | corr(|r_d|)={np.corrcoef(x, abs_rd)[0,1]:+.3f}  corr(vol_d)={np.corrcoef(x, dv)[0,1]:+.3f}")

# Check previous day's return sign/vol conditioning on news (trend vs reversal regime!)
print("\n=== 13. REGIME CONDITIONING: DO MOMENTUM OR NEWS DIFFER IN HIGH/LOW VOL OR UP/DOWN TREND? ===")
rv20 = pd.Series(r_d).rolling(20).std().shift(1).values
tr20 = pd.Series(r_d).rolling(20).sum().shift(1).values
m_hi = rv20 > np.nanmedian(rv20)
m_lo = rv20 <= np.nanmedian(rv20)
m_up = tr20 > 0
m_dn = tr20 <= 0
for nm, x in [("ENE_po", ene_po), ("SUP_ac", sup_ac), ("INV_po", inv_po), ("INV_ac", inv_ac), ("ENE_po-SUP_ac", ene_po - sup_ac)]:
    print(f"  {nm:15s} | hiV={np.corrcoef(x[m_hi],r_d[m_hi])[0,1]:+.3f} loV={np.corrcoef(x[m_lo],r_d[m_lo])[0,1]:+.3f} | "
          f"UP={np.corrcoef(x[m_up],r_d[m_up])[0,1]:+.3f} DN={np.corrcoef(x[m_dn],r_d[m_dn])[0,1]:+.3f}")
# Momentum by vol regime
p12 = pd.Series(lret).rolling(12).sum().values
f12 = np.full(DEV_N, np.nan); f12[:-12] = np.log(c[12:] / c[:-12])
rv_h = pd.Series(lret).rolling(120).std().values
v_ok = ~np.isnan(f12) & ~np.isnan(rv_h)
mh = v_ok & (rv_h > np.nanmedian(rv_h))
ml = v_ok & (rv_h <= np.nanmedian(rv_h))
tr_h = pd.Series(lret).rolling(240).sum().values
mu = v_ok & (tr_h > 0)
md = v_ok & (tr_h <= 0)
print(f"  MOM(12->12)     | hiV={np.corrcoef(p12[mh],f12[mh])[0,1]:+.3f} loV={np.corrcoef(p12[ml],f12[ml])[0,1]:+.3f} | "
      f"UP={np.corrcoef(p12[mu],f12[mu])[0,1]:+.3f} DN={np.corrcoef(p12[md],f12[md])[0,1]:+.3f}")
