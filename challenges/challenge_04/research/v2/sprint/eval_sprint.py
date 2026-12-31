"""Stage 2: Reproducible evaluation of prior-chosen hypotheses vs strong.capped.

Uses challenges.challenge_04.lab.search.paths on BOTH complete reused histories (Practice & Challenge 4)
across base (2.5bp/side, lag 0), late (2.5bp/side, lag 1), and stress (5bp/side, lag 1).

All hypotheses were frozen from Stage 1 (probe_prior.py, strictly F1-F8, bar < 16752)
before evaluating F9 (last 170 days). Single-threaded, offline only.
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
from challenges.challenge_04.lab.search import paths, sr

OUT_CSV = Path(__file__).resolve().parent / "sprint_results.csv"


def build_variants(b, n, f, r):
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

    neg, pos = flag("INVE_pre-"), flag("INVE_pre+")
    prev = lag(flag("INVE_int+"))
    j = flag("INVE_aft+")
    pair = neg + pos - 1
    energy = net("ENER")
    gt = net("GEOP") * net("TRAD")
    trade_pre = net("TRAD", ["pre"])
    geo_aft = net("GEOP", ["aft"])
    es = energy * trade_pre + energy * geo_aft
    mod_base = gt + np.sign(es)
    core_strong = pair + 2 * j - prev
    base = core_strong + mod_base

    # Prior-chosen semantic terms (from Stage 1, F1-F8 only)
    tg_aligned = np.sign(
        net("TRAD", ["pre"]) * net("GEOP", ["pre"])
        + net("TRAD", ["aft"]) * net("GEOP", ["aft"])
    )
    dm = net("PHYS", ["pre", "aft"])
    supp_phys = net("SUPP", ["pre", "aft"]) * dm
    macr_trad = net("MACR", ["pre", "aft"]) * net("TRAD", ["pre", "aft"])
    ener_int_l1 = lag(flag("ENER_int-"))
    conflict_p1 = ((pair == 1) & (mod_base < 0)).astype(int)
    supp_aft_pair = flag("SUPP_aft+") + flag("SUPP_aft-") - 1  # expected weekday-alias trap

    # Also test simple unclipped-vs-clipped check for policy-vs-pair sanity:
    # H1..H9 vs strong.capped (and H10: conflict_override on unclipped base, plus H11: -phys_int_l1)
    phys_int_l1 = lag(net("PHYS", ["int"]))

    raw = {
        "strong.capped": base,
        "H1_tg_aligned_only": core_strong + tg_aligned + np.sign(es),
        "H2_tg_aligned_boost": base + tg_aligned,
        "H3_minus_dm": base - dm,
        "H4_minus_supp_phys": base - supp_phys,
        "H5_macr_trad": base + macr_trad,
        "H6_ener_int_l1": base + ener_int_l1,
        "H7_conflict_override": base - conflict_p1,
        "H8_tg_boost_minus_dm": base + tg_aligned - dm,
        "H9_supp_aft_pair_trap": base - supp_aft_pair,
        "H10_minus_phys_int_l1": base - phys_int_l1,
        "H11_tg_only_minus_dm": core_strong + tg_aligned + np.sign(es) - dm,
    }
    av = f.filter(regex="aft|pre").sum(axis=1).gt(0).values
    out = {k: (np.clip(x, -2, 2) * av).repeat(12).astype("int8") for k, x in raw.items()}

    # Parity check against challenges.challenge_04.lab.links.links()["strong.capped"]
    ref = links(b, n, f, r)["strong.capped"]
    np.testing.assert_array_equal(out["strong.capped"], ref)
    return out


def turnover_and_trades(q):
    # q shape (18792,), slice [432:] matching paths()
    z = q[432:].reshape(9, 2040).copy()
    z[:, 0] = 0
    chg = np.abs(np.diff(z, axis=1, prepend=0)).sum(axis=1)  # lots traded per 170d round
    # completed trades per round (flat->open->flat)
    tr = []
    for rd in z:
        prev = 0
        cnt = 0
        for v in rd:
            if prev != 0 and (v == 0 or (v * prev < 0)):
                cnt += 1
            prev = v
        tr.append(cnt)
    return chg, np.array(tr)


def main():
    frames = []
    diff_info = {}
    for name, args in books().items():
        b, n, f, r = args
        tag = "PR" if name.startswith("P") else "C4"
        q = build_variants(*args)
        keys = list(q.keys())
        mat = np.stack([q[k] for k in keys])

        # Exact fraction of days differing from strong.capped (prior vs F9)
        base_d = q["strong.capped"][::12]
        df = pd.DataFrame(index=keys)
        for k in keys:
            kd = q[k][::12]
            df.loc[k, f"{tag}_chg_d_prior"] = int((kd[36:1396] != base_d[36:1396]).sum())
            df.loc[k, f"{tag}_chg_d_last"] = int((kd[1396:] != base_d[1396:]).sum())
            chg, tr = turnover_and_trades(q[k])
            df.loc[k, f"{tag}_lots_last"] = int(chg[8])
            df.loc[k, f"{tag}_tr_last"] = int(tr[8])

        for case, fee, delay in [("base", 2.5, 0), ("late", 2.5, 1), ("stress", 5, 1)]:
            x = paths(b, mat, fee, delay)  # shape (n_var, 9, 2040)
            for win, y in [
                ("prior", x[:, :8]),   # F1-F8 (1360d)
                ("early", x[:, :6]),   # F1-F6 (1020d)
                ("dev", x[:, 6:8]),    # F7-F8 (340d)
                ("r510", x[:, 6:]),    # F7-F9 (latest 510d)
                ("last", x[:, 8:]),    # F9 (last 170d)
                ("full", x),           # F1-F9 (1530d)
            ]:
                df[f"{tag}_{case}_{win}"] = sr(y.reshape(len(keys), -1))
        frames.append(df)

    res = pd.concat(frames, axis=1)
    res.to_csv(OUT_CSV)

    # Print compact readable tables
    for case in ("base", "late", "stress"):
        print(f"\n=== CASE: {case} (paths fee/delay: base=2.5/0, late=2.5/1, stress=5/1) ===")
        print(f"{'variant':22s} | {'PR_pri':>6s} {'C4_pri':>6s} | {'PR_dev':>6s} {'C4_dev':>6s} | {'PR_510':>6s} {'C4_510':>6s} | {'PR_170':>6s} {'C4_170':>6s} | {'PR_ful':>6s} {'C4_ful':>6s} | {'d510_min':>8s} {'d170_min':>8s}")
        print("-" * 124)
        b_p510 = res.loc["strong.capped", f"PR_{case}_r510"]
        b_c510 = res.loc["strong.capped", f"C4_{case}_r510"]
        b_p170 = res.loc["strong.capped", f"PR_{case}_last"]
        b_c170 = res.loc["strong.capped", f"C4_{case}_last"]
        for k in res.index:
            d510 = min(res.loc[k, f"PR_{case}_r510"] - b_p510, res.loc[k, f"C4_{case}_r510"] - b_c510)
            d170 = min(res.loc[k, f"PR_{case}_last"] - b_p170, res.loc[k, f"C4_{case}_last"] - b_c170)
            print(
                f"{k:22s} | "
                f"{res.loc[k, f'PR_{case}_prior']:+6.2f} {res.loc[k, f'C4_{case}_prior']:+6.2f} | "
                f"{res.loc[k, f'PR_{case}_dev']:+6.2f} {res.loc[k, f'C4_{case}_dev']:+6.2f} | "
                f"{res.loc[k, f'PR_{case}_r510']:+6.2f} {res.loc[k, f'C4_{case}_r510']:+6.2f} | "
                f"{res.loc[k, f'PR_{case}_last']:+6.2f} {res.loc[k, f'C4_{case}_last']:+6.2f} | "
                f"{res.loc[k, f'PR_{case}_full']:+6.2f} {res.loc[k, f'C4_{case}_full']:+6.2f} | "
                f"{d510:+8.2f} {d170:+8.2f}"
            )

    print("\n=== CHANGED DAYS & LAST-170 ACTIVITY ===")
    cols = ["PR_chg_d_prior", "C4_chg_d_prior", "PR_chg_d_last", "C4_chg_d_last", "PR_lots_last", "C4_lots_last", "PR_tr_last", "C4_tr_last"]
    print(res[cols].astype(int).to_string())

    # Fold-by-fold late (2.5bp, L1) delta vs strong.capped for top interesting variants
    print("\n=== FOLD-BY-FOLD (F1..F9) LATE (2.5bp, L1) SHARPE: KEY VARIANTS ===")
    pick = ["strong.capped", "H1_tg_aligned_only", "H2_tg_aligned_boost", "H3_minus_dm", "H4_minus_supp_phys", "H5_macr_trad", "H6_ener_int_l1", "H7_conflict_override", "H9_supp_aft_pair_trap"]
    for name, args in books().items():
        b = args[0]
        tag = "PR" if name.startswith("P") else "C4"
        q = build_variants(*args)
        mat = np.stack([q[k] for k in pick])
        x = paths(b, mat, 2.5, 1)
        flds = sr(x)
        print(f"  [{tag}]")
        for i, k in enumerate(pick):
            s = " ".join(f"{v:+5.2f}" for v in flds[i])
            pos_cnt = int((flds[i] > flds[0]).sum()) if i > 0 else 0
            print(f"    {k:22s}: {s}  (beats_base={pos_cnt}/9)")

    print(f"\nSaved {OUT_CSV}")


if __name__ == "__main__":
    main()
