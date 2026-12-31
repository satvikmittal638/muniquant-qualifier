"""Stage 1 (PRIOR ONLY: F1-F8, day < 1396, bar < 16752) semantic feature diagnostics.

Strictly excludes the last 170 days (F9, bars 16752..18791) when inspecting signals
and choosing candidate incremental additions over challenges.challenge_04.lab.links.strong.capped.
Single-threaded, offline only.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from challenges.challenge_04.lab.tapes import books
from challenges.challenge_04.lab.links import links

PRIOR_DAYS = 1396  # 1396 * 12 = 16752 bars (excludes final 170 days = 2040 bars)
WARM_DAYS = 36     # 36 * 12 = 432 bars (matches challenges.challenge_04.lab.search.paths)


def build_candidates(b, n, f, r):
    """Small, economically motivated semantic candidate set (no broad sweep)."""
    def flag(k):
        return f[k].gt(0).astype(int).values if k in f else np.zeros(len(f), dtype=int)

    def net(cat, ws=("pre", "aft")):
        s = np.zeros(len(f), dtype=float)
        for w in ws:
            kp, km = f"{cat}_{w}+", f"{cat}_{w}-"
            if kp in f:
                s = s + f[kp].values
            if km in f:
                s = s - f[km].values
        return np.sign(s)

    def lag(x):
        return np.r_[0, x[:-1]]

    def sgn_cnt(col, ws, sgn):
        # mean strength of matching headlines on day d
        sub = n[(n.window.str[:3].isin(ws)) & (n.category.str[:4] == col) & (n.sentiment == sgn)]
        if len(sub) == 0:
            return np.zeros(len(f), dtype=float)
        g = sub.groupby(sub.tradable_from_bar.dt.normalize())["strength"].mean()
        return g.reindex(f.index, fill_value=0.0).values

    # Base strong.capped daily position (before clip/avail)
    neg, pos = flag("INVE_pre-"), flag("INVE_pre+")
    prev_ip = lag(flag("INVE_int+"))
    j = flag("INVE_aft+")
    pair = neg + pos - 1
    energy = net("ENER")
    gt = net("GEOP") * net("TRAD")
    trade_pre = net("TRAD", ["pre"])
    geo_aft = net("GEOP", ["aft"])
    es = energy * trade_pre + energy * geo_aft
    base_raw = pair + 2 * j - prev_ip + gt + np.sign(es)
    base_clip = np.clip(base_raw, -2, 2)

    # Family 1: Pre-open / after-close supply & inventory (presence, quotas, contradictions)
    supp_aft_pair = flag("SUPP_aft+") + flag("SUPP_aft-") - 1          # -1 neither, 0 one, +1 both
    ener_pre_pair = flag("ENER_pre+") + flag("ENER_pre-") - 1          # -1 neither, 0 one, +1 both
    inve_aft_neg = flag("INVE_aft-")                                   # common ~0.66/day
    inve_all_open_both = ((neg + pos) == 2).astype(int) - ((neg + pos) == 0).astype(int)
    supp_pre_net = net("SUPP", ["pre"])                                # check if rare!
    ener_aft_net = net("ENER", ["aft"])                                # check if rare!
    supp_pre_rare_x_inve = supp_pre_net * pair                         # supply shock confirms/contradicts inv pair
    ener_aft_rare_x_inve = ener_aft_net * pair
    inve_aft_neg_x_supp_pre = -flag("SUPP_pre-") * (1 - neg)           # shortage w/o inv draw
    supp_aft_pair_x_pair = supp_aft_pair * pair                        # quota coincidence
    inve_pre_net = net("INVE", ["pre"])                                # +1 only pos, -1 only neg, 0 both/neither
    supp_inve_net_agree = net("SUPP", ["pre", "aft"]) * np.where(pair != 0, pair, 0)
    # Inventory + supply scarce net (all 4 rare windows): SUPP_pre- and ENER_aft- and INVE_aft+
    scarce_supply_pair = flag("SUPP_pre+") + flag("SUPP_pre-")         # any rare pre-open supply
    scarce_supp_neg = flag("SUPP_pre-")
    scarce_supp_pos = flag("SUPP_pre+")
    scarce_ener_neg = flag("ENER_aft-")
    scarce_ener_pos = flag("ENER_aft+")

    # Family 2: Scarce policy signals & reliability / contradictions
    supp_open_net = net("SUPP", ["pre", "aft"])
    macr_open_net = net("MACR", ["pre", "aft"])
    prod_open_net = net("PROD", ["pre", "aft"])
    phys_open_net = net("PHYS", ["pre", "aft"])
    st = supp_open_net * net("TRAD")
    sg = supp_open_net * net("GEOP")
    mt = macr_open_net * net("TRAD")
    mg = macr_open_net * net("GEOP")
    tg_win_aligned = net("TRAD", ["pre"]) * net("GEOP", ["pre"]) + net("TRAD", ["aft"]) * net("GEOP", ["aft"])
    tg_cross_win = net("TRAD", ["aft"]) * net("GEOP", ["pre"])
    ener_x_trad_aft = energy * net("TRAD", ["aft"])
    ener_x_geop_pre = energy * net("GEOP", ["pre"])
    policy_x_pair = np.sign(net("TRAD") + net("GEOP")) * pair
    phys_x_trad = phys_open_net * net("TRAD")
    phys_x_geop = phys_open_net * net("GEOP")
    supp_x_phys = supp_open_net * phys_open_net
    # Asymmetric GT check: +1 from (+,+) vs (-,-); -1 from (+,-) vs (-,+)
    tp_gp = ((net("TRAD") > 0) & (net("GEOP") > 0)).astype(int)
    tm_gm = ((net("TRAD") < 0) & (net("GEOP") < 0)).astype(int)
    tp_gm = ((net("TRAD") > 0) & (net("GEOP") < 0)).astype(int)
    tm_gp = ((net("TRAD") < 0) & (net("GEOP") > 0)).astype(int)

    # Family 3: Yesterday's physical news (intraday and opening)
    phys_int_net_l1 = lag(net("PHYS", ["int"]))
    phys_int_pos_l1 = lag(flag("PHYS_int+"))
    phys_int_neg_l1 = lag(flag("PHYS_int-"))
    phys_int_any_l1 = lag(np.clip(flag("PHYS_int+") + flag("PHYS_int-"), 0, 1))
    phys_open_net_l1 = lag(phys_open_net)
    phys_open_any_l1 = lag(np.clip(flag("PHYS_pre+") + flag("PHYS_pre-") + flag("PHYS_aft+") + flag("PHYS_aft-"), 0, 1))
    phys_aft_any_l1 = lag(np.clip(flag("PHYS_aft+") + flag("PHYS_aft-"), 0, 1))
    phys_l1_x_pair = phys_int_net_l1 * pair
    phys_l1_x_phys_today = phys_int_net_l1 * phys_open_net
    phys_open_l1_x_pair = phys_open_net_l1 * pair
    phys_open_l1_x_supp = phys_open_net_l1 * supp_open_net
    phys_int_l1_x_supp = phys_int_net_l1 * supp_open_net
    phys_int_l1_x_ener = phys_int_net_l1 * energy
    phys_int_l1_x_inve_int_l1 = phys_int_net_l1 * lag(net("INVE", ["int"]))
    phys_any_l1_x_inve_int_l1 = phys_int_any_l1 * prev_ip
    phys_aft_today_any = np.clip(flag("PHYS_aft+") + flag("PHYS_aft-"), 0, 1)

    # Family 4: Signal reliability / contradiction / strength
    inve_pre_str_neg = sgn_cnt("INVE", ["pre"], "negative")
    inve_pre_str_pos = sgn_cnt("INVE", ["pre"], "positive")
    inve_pre_str_diff = inve_pre_str_pos - inve_pre_str_neg
    inve_pre_both_hi = ((neg & pos) & ((inve_pre_str_pos + inve_pre_str_neg) > 1.0)).astype(int)
    inve_int_pos_l1_str = lag(sgn_cnt("INVE", ["int"], "positive"))
    base_conflict = ((pair != 0) & ((gt + np.sign(es)) * pair < 0)).astype(int)
    # Also check: when j=1 (rare INVE_aft+) vs pair=-1 (contradiction), and core vs mod conflict
    rare_supp_l1_neg = lag(flag("SUPP_int-"))
    rare_ener_l1_neg = lag(flag("ENER_int-"))
    phys_pre_any = np.clip(flag("PHYS_pre+") + flag("PHYS_pre-"), 0, 1)

    cands = {
        # F1
        "F1_supp_aft_pair": supp_aft_pair,
        "F1_ener_pre_pair": ener_pre_pair,
        "F1_inve_aft_neg": inve_aft_neg,
        "F1_supp_pre_net": supp_pre_net,
        "F1_ener_aft_net": ener_aft_net,
        "F1_scarce_supp_neg": scarce_supp_neg,
        "F1_scarce_supp_pos": scarce_supp_pos,
        "F1_scarce_ener_neg": scarce_ener_neg,
        "F1_scarce_ener_pos": scarce_ener_pos,
        "F1_supp_pre_x_pair": supp_pre_rare_x_inve,
        "F1_ener_aft_x_pair": ener_aft_rare_x_inve,
        "F1_supp_aft_pair_x_pair": supp_aft_pair_x_pair,
        "F1_supp_inve_agree": supp_inve_net_agree,
        # F2
        "F2_supp_x_trad": st,
        "F2_supp_x_geop": sg,
        "F2_macr_x_trad": mt,
        "F2_macr_x_geop": mg,
        "F2_tg_win_aligned": tg_win_aligned,
        "F2_tg_cross_win": tg_cross_win,
        "F2_ener_x_trad_aft": ener_x_trad_aft,
        "F2_ener_x_geop_pre": ener_x_geop_pre,
        "F2_policy_x_pair": policy_x_pair,
        "F2_phys_x_trad": phys_x_trad,
        "F2_phys_x_geop": phys_x_geop,
        "F2_supp_x_phys": supp_x_phys,
        "F2_gt_pp": tp_gp,
        "F2_gt_mm": tm_gm,
        "F2_gt_pm": tp_gm,
        "F2_gt_mp": tm_gp,
        # F3
        "F3_phys_int_net_l1": phys_int_net_l1,
        "F3_phys_int_pos_l1": phys_int_pos_l1,
        "F3_phys_int_neg_l1": phys_int_neg_l1,
        "F3_phys_int_any_l1": phys_int_any_l1,
        "F3_phys_open_net_l1": phys_open_net_l1,
        "F3_phys_open_any_l1": phys_open_any_l1,
        "F3_phys_aft_any_l1": phys_aft_any_l1,
        "F3_phys_l1_x_pair": phys_l1_x_pair,
        "F3_phys_l1_x_phys_today": phys_l1_x_phys_today,
        "F3_phys_open_l1_x_pair": phys_open_l1_x_pair,
        "F3_phys_open_l1_x_supp": phys_open_l1_x_supp,
        "F3_phys_int_l1_x_supp": phys_int_l1_x_supp,
        "F3_phys_int_l1_x_ener": phys_int_l1_x_ener,
        "F3_phys_int_l1_x_inve_l1": phys_int_l1_x_inve_int_l1,
        "F3_phys_aft_today_any": phys_aft_today_any,
        "F3_phys_pre_any": phys_pre_any,
        # F4
        "F4_rare_supp_l1_neg": rare_supp_l1_neg,
        "F4_rare_ener_l1_neg": rare_ener_l1_neg,
        "F4_inve_pre_str_diff": np.sign(inve_pre_str_diff) * (np.abs(inve_pre_str_diff) > 0.25),
        "F4_inve_pre_both_hi": inve_pre_both_hi,
        "F4_inve_int_pos_l1_hi": (inve_int_pos_l1_str > 0.5).astype(int),
        "F4_base_conflict": base_conflict,
    }
    return base_raw, base_clip, cands


def corr_safe(x, y):
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def main():
    data = books()
    # Residualize daily return against base_clip * slope estimated on prior F1-8 ONLY
    stats = {}
    for name, (b, n, f, r) in data.items():
        # Strictly truncate to PRIOR_DAYS (no access to F9!)
        fp = f.iloc[:PRIOR_DAYS]
        rp = r.iloc[:PRIOR_DAYS].to_numpy(float)
        bp = b.iloc[: PRIOR_DAYS * 12]
        np_ = n[n.tradable_from_bar < b.index[PRIOR_DAYS * 12]]
        base_raw, base_clip, cands = build_candidates(bp, np_, fp, rp)

        # Verify base matches challenges.challenge_04.lab.links strong.capped on prior
        lk = links(bp, np_, fp, pd.Series(rp, index=fp.index))["strong.capped"][::12]
        av = fp.filter(regex="aft|pre").sum(axis=1).gt(0).values
        assert np.array_equal((base_clip * av).astype("int8"), lk), f"Mismatch {name}"

        # Slices strictly within PRIOR: F1-6 = [36:1056], F7-8 = [1056:1396]
        s_all = slice(WARM_DAYS, PRIOR_DAYS)
        s_early = slice(WARM_DAYS, WARM_DAYS + 6 * 170)
        s_dev = slice(WARM_DAYS + 6 * 170, PRIOR_DAYS)

        # Simple prior residual: r - beta * base_clip (fit on s_all prior)
        x0 = base_clip[s_all]
        beta = (x0 @ rp[s_all]) / (x0 @ x0)
        resid = rp - beta * base_clip
        stats[name] = (base_raw, base_clip, cands, rp, resid, s_all, s_early, s_dev, fp)

        print(f"=== {name} PRIOR ONLY (F1-6: 1020d, F7-8: 340d; F9 untouched) | beta={beta:.2f} bp/lot ===")
        for col in ["SUPP_pre+", "SUPP_pre-", "ENER_aft+", "ENER_aft-", "SUPP_aft+", "SUPP_aft-", "INVE_aft-", "INVE_aft+", "INVE_pre-", "INVE_pre+", "PHYS_aft+", "PHYS_aft-", "PHYS_pre+", "PHYS_pre-", "PHYS_int+", "PHYS_int-"]:
            vals = fp[col].values[s_all] if col in fp else np.zeros(s_all.stop - s_all.start)
            print(f"  cnt {col:10s}: >0 on {int((vals>0).sum()):4d}/{len(vals)} ({(vals>0).mean():.3f})", end="")
            if col.endswith("+") or col.endswith("-"):
                if col in ("SUPP_pre-", "ENER_aft-", "SUPP_aft-", "INVE_aft+", "INVE_pre+", "PHYS_aft-", "PHYS_pre-", "PHYS_int-"):
                    print()
                else:
                    print(" |", end="")
        print()

    # Cross-tape comparison table on RESIDUALIZED returns (F1-6 and F7-8) and RAW returns
    print("\n=== CANDIDATE CORRELATIONS WITH RESIDUAL (r - beta*strong.capped) & RAW RETURN (PRIOR ONLY) ===")
    print(f"{'feature':26s} | {'PR_e_raw':>8s} {'C4_e_raw':>8s} | {'PR_d_raw':>8s} {'C4_d_raw':>8s} | {'PR_e_res':>8s} {'C4_e_res':>8s} | {'PR_d_res':>8s} {'C4_d_res':>8s} | {'nPR':>4s} {'nC4':>4s} | {'4/4?':>4s}")
    print("-" * 130)
    pr = stats["Practice"]
    c4 = stats["Challenge 4"]
    keys = list(pr[2].keys())
    rows = []
    for k in keys:
        vals = []
        for s_name, st in [("PR", pr), ("C4", c4)]:
            x = st[2][k]
            rp, res, s_all, s_early, s_dev = st[3], st[4], st[5], st[6], st[7]
            vals.append((
                corr_safe(x[s_early], rp[s_early]),
                corr_safe(x[s_dev], rp[s_dev]),
                corr_safe(x[s_early], res[s_early]),
                corr_safe(x[s_dev], res[s_dev]),
                int((x[s_all] != 0).sum()),
            ))
        pe_r, pd_r, pe_res, pd_res, npr = vals[0]
        ce_r, cd_r, ce_res, cd_res, nc4 = vals[1]
        same4 = (pe_res * ce_res > 0) and (pd_res * cd_res > 0) and (pe_res * pd_res > 0)
        score = min(abs(pe_res), abs(ce_res), abs(pd_res), abs(cd_res)) if same4 else 0.0
        rows.append((score, k, pe_r, ce_r, pd_r, cd_r, pe_res, ce_res, pd_res, cd_res, npr, nc4, same4))
    rows.sort(key=lambda t: (-t[0], -min(abs(t[6]), abs(t[7]))))
    for _, k, pe_r, ce_r, pd_r, cd_r, pe_res, ce_res, pd_res, cd_res, npr, nc4, same4 in rows:
        mark = "YES" if same4 else ""
        print(f"{k:26s} | {pe_r:+8.3f} {ce_r:+8.3f} | {pd_r:+8.3f} {cd_r:+8.3f} | {pe_res:+8.3f} {ce_res:+8.3f} | {pd_res:+8.3f} {cd_res:+8.3f} | {npr:4d} {nc4:4d} | {mark:>4s}")

    # Also check raw conditional mean bp for key states (SUPP_aft pair, ENER_pre pair, PHYS_l1) & base_raw clipping saturation
    print("\n=== DIAGNOSTIC: MEAN RAW & RESIDUAL RETURN (bp) BY STATE (PRIOR F1-6 / F7-8) ===")
    for label, fn in [
        ("SUPP_aft pair", lambda st: st[2]["F1_supp_aft_pair"]),
        ("ENER_pre pair", lambda st: st[2]["F1_ener_pre_pair"]),
        ("F1_supp_pre_net", lambda st: st[2]["F1_supp_pre_net"]),
        ("F1_ener_aft_net", lambda st: st[2]["F1_ener_aft_net"]),
        ("F3_phys_int_net_l1", lambda st: st[2]["F3_phys_int_net_l1"]),
        ("F3_phys_open_net_l1", lambda st: st[2]["F3_phys_open_net_l1"]),
        ("F3_phys_int_any_l1", lambda st: st[2]["F3_phys_int_any_l1"]),
        ("F3_phys_aft_any_l1", lambda st: st[2]["F3_phys_aft_any_l1"]),
        ("F3_phys_aft_today_any", lambda st: st[2]["F3_phys_aft_today_any"]),
        ("F3_phys_pre_any", lambda st: st[2]["F3_phys_pre_any"]),
        ("F4_rare_supp_l1_neg", lambda st: st[2]["F4_rare_supp_l1_neg"]),
        ("F4_rare_ener_l1_neg", lambda st: st[2]["F4_rare_ener_l1_neg"]),
        ("F4_inve_pre_both_hi", lambda st: st[2]["F4_inve_pre_both_hi"]),
        ("base_raw (clipped vs raw)", lambda st: np.clip(st[0], -3, 3)),
    ]:
        print(f"  [{label}]")
        for nm, st in [("PR", pr), ("C4", c4)]:
            x = fn(st)
            rp, res, s_e, s_d = st[3], st[4], st[6], st[7]
            parts = []
            for v in sorted(np.unique(x[st[5]])):
                me = (x[s_e] == v)
                md = (x[s_d] == v)
                parts.append(
                    f"{int(v):+d}:e={rp[s_e][me].mean():+5.1f}({res[s_e][me].mean():+5.1f},n={me.sum()}) "
                    f"d={rp[s_d][md].mean():+5.1f}({res[s_d][md].mean():+5.1f},n={md.sum()})"
                )
            print(f"    {nm}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
