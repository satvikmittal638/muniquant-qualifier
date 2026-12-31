"""Automated research for one challenge:   python -P research.py <history folder> [out config.json]
Scans the rule families the generator is known to use, block by block (170 trading days = one live session, counted
back from the end of the history), classifies each rule as ALIVE / DORMANT / noise, simulates the resulting strategy
per block and writes the config the bot trades from."""
from __future__ import annotations
import sys, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import features as FT
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 60)
ANN = np.sqrt(252 * 12); BLOCK = 170; SIGMA_FLOOR = 60.0


def welch(a, b):
    if len(a) < 5 or len(b) < 5: return 0.0
    v = a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)
    return float((a.mean() - b.mean()) / np.sqrt(v)) if v > 0 else 0.0


def tstat(a):
    return float(a.mean() / a.std(ddof=1) * np.sqrt(len(a))) if len(a) > 5 and a.std() > 0 else 0.0


def load(folder):
    h = pd.read_csv(Path(folder) / "prices_hourly.csv", parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    n = pd.read_csv(Path(folder) / "news.csv", parse_dates=["timestamp", "tradable_from_bar"]).sort_values("timestamp").reset_index(drop=True)
    X = FT.build(pd.DatetimeIndex(h.timestamp), h.close.values.astype(float), float(h.open.iloc[0]), n)
    return h, n, X


def day_cells(X, nd):
    """Presence per day of every overnight headline cell (known before the 08:00 open)."""
    g = lambda nm: X["n0_" + nm].values.reshape(nd, 12)[:, 0] > 0
    C = {}
    for c in FT.CATS:
        k = c[:4]
        for s in ("pos", "neg"):
            C[f"{k}_{s}_pre"] = g(f"{k}_{s}_pre"); C[f"{k}_{s}_aft"] = g(f"{k}_{s}_aft")
            C[f"{k}_{s}_ovn"] = C[f"{k}_{s}_pre"] | C[f"{k}_{s}_aft"]
        for w in ("pre", "aft", "ovn"):
            C[f"{k}_any_{w}"] = C[f"{k}_pos_{w}"] | C[f"{k}_neg_{w}"]
    return C


def main(folder, out=None):
    t0 = time.time()
    h, n, X = load(folder)
    y = X.y.values; N = len(y); nd = N // 12
    assert N % 12 == 0, "history is not 12 bars per day"
    Y = y.reshape(nd, 12); dret = Y.sum(1); wd = X.wd.values.reshape(nd, 12)[:, 0]
    age = (nd - 1 - np.arange(nd)) // BLOCK                      # 0 = most recent block
    nb = int(age.max()) + 1; blk = nb - 1 - age                   # chronological block id, last = nb-1
    recent = age <= 1; last = age == 0
    dates = X.index.values.reshape(nd, 12)[:, 0]
    print(f"== {folder}\n   {nd} days, {N} bars, {len(n)} headlines, {str(dates[0])[:10]} .. {str(dates[-1])[:10]}; price {h.close.iloc[0]:.0f} -> {h.close.iloc[-1]:.0f}")
    print(f"   blocks of {BLOCK} days from the end: {nb} (block {nb-1} = last {BLOCK} days, starts {str(dates[last][0])[:10]})")
    print(f"   bar sd {y.std():.1f} bps, day sd {dret.std():.0f} bps; per-block bar sd:", [round(float(y[np.repeat(blk, 12) == b].std()), 1) for b in range(nb)])
    sigma = max(float(dret.std()), SIGMA_FLOOR)

    # ---------------------------------------------------------------- A. day rules: weekday x overnight cell, present vs absent
    C = day_cells(X, nd); rows = []
    for nm, p in C.items():
        for w in [-1] + list(range(5)):
            m = (wd == w) if w >= 0 else np.ones(nd, bool)
            a, b = dret[m & p], dret[m & ~p]
            if len(a) < 8 or len(b) < 8: continue
            tb = [welch(dret[m & p & (blk == k)], dret[m & ~p & (blk == k)]) for k in range(nb)]
            rows.append(dict(cell=nm, wd=w, n_pres=len(a), n_abs=len(b), t_full=welch(a, b),
                             t_recent=welch(dret[m & p & recent], dret[m & ~p & recent]), t_last=tb[-1], tb=tb,
                             nr_pres=int((m & p & recent).sum()), nr_abs=int((m & ~p & recent).sum()),
                             mp_recent=float(dret[m & p & recent].mean()) if (m & p & recent).sum() else 0.0,
                             ma_recent=float(dret[m & ~p & recent].mean()) if (m & ~p & recent).sum() else 0.0))
    R = pd.DataFrame(rows); ntests = len(R)
    R["sign_cons"] = [np.mean(np.sign([v for v in tb if v != 0]) == np.sign(tf)) if any(v != 0 for v in tb) else 0 for tb, tf in zip(R.tb, R.t_full)]
    R["t_blockmax"] = [max(tb, key=abs) for tb in R.tb]
    R["persistent"] = (R.t_full.abs() >= 4.3) & (R.sign_cons >= 0.8) & (R.t_recent.abs() >= 2.0) & (np.sign(R.t_recent) == np.sign(R.t_full))
    R["fresh"] = ~R.persistent & (R.t_recent.abs() >= 4.0) & (R.nr_pres >= 10) & (R.nr_abs >= 10) & (np.sign(R.t_last) == np.sign(R.t_recent))
    R["weak"] = ~R.persistent & ~R.fresh & (R.t_full.abs() >= 3.2) & (R.sign_cons >= 0.8) & (R.t_recent.abs() >= 1.0) & (np.sign(R.t_recent) == np.sign(R.t_full)) & (R.n_pres >= 60) & (R.n_abs >= 60)
    R["alive"] = R.persistent | R.fresh | R.weak
    R["dormant"] = ~R.alive & ((R.t_blockmax.abs() >= 5.0) | (R.t_full.abs() >= 6.0))
    show = R.reindex(R.t_full.abs().sort_values(ascending=False).index).head(12)
    print(f"\n== A. day rules (weekday x overnight headline present/absent), {ntests} tests. Top by |t_full|; tb = t per block (old -> new)")
    for r in show.itertuples():
        print(f"   {r.cell:13s} {FT.WD[r.wd] if r.wd >= 0 else 'all'} n {r.n_pres:4d}/{r.n_abs:4d} t_full {r.t_full:6.1f} t_recent {r.t_recent:5.1f} t_last {r.t_last:5.1f} {'ALIVE' if r.alive else ('DORMANT' if r.dormant else '')}  tb " + " ".join(f"{v:5.1f}" for v in r.tb))
    print("   top by |t_recent| (last 2 blocks):")
    for r in R.reindex(R.t_recent.abs().sort_values(ascending=False).index).head(8).itertuples():
        print(f"   {r.cell:13s} {FT.WD[r.wd] if r.wd >= 0 else 'all'} n {r.n_pres:4d}/{r.n_abs:4d} t_full {r.t_full:6.1f} t_recent {r.t_recent:5.1f} t_last {r.t_last:5.1f} means recent {r.mp_recent:6.1f}/{r.ma_recent:6.1f} {'ALIVE' if r.alive else ('DORMANT' if r.dormant else '')}")

    def pick(df, key):                                           # greedy, one rule per (category, weekday scope)
        chosen = []
        for r in df.reindex(df[key].abs().sort_values(ascending=False).index).itertuples():
            cat = r.cell[:4]
            if any(c["cell"][:4] == cat and (c["wd"] == r.wd or c["wd"] == -1 or r.wd == -1) for c in chosen): continue
            if any(c["wd"] == r.wd and r.wd >= 0 for c in chosen) and abs(getattr(r, key)) < 6: continue   # second rule on a weekday must be strong
            chosen.append(dict(cell=r.cell, wd=int(r.wd), tb=r.tb, t_full=r.t_full, t_recent=r.t_recent, fresh=bool(getattr(r, "fresh", False)), weak=bool(getattr(r, "weak", False)), n_pres=int(r.n_pres), n_abs=int(r.n_abs)))
        return chosen
    rules = []
    R["rank_key"] = np.where(R.fresh, R.t_recent, R.t_full)
    for kind, df, key in (("alive", R[R.alive], "rank_key"), ("dormant", R[R.dormant], "t_blockmax")):
        for c in pick(df, key):
            if any(q["cell"][:4] == c["cell"][:4] and q["wd"] == c["wd"] for q in rules): continue
            p = C[c["cell"]]; m = (wd == c["wd"]) if c["wd"] >= 0 else np.ones(nd, bool)
            sgn = np.sign(c["t_recent"] if (kind == "alive" and c["fresh"]) else c["t_full"]); knd = kind
            if kind == "alive" and c["fresh"]:                   # only seen in the last two blocks: half weight
                rare = min(c["n_pres"], c["n_abs"]) / (c["n_pres"] + c["n_abs"]) < 0.12   # rare-headline rules have not persisted so far
                good, shrink, p0, knd = recent, 0.8, (0.25 if rare else 0.5), "fresh"
            elif kind == "alive" and c["weak"]:                  # consistent sign in most blocks but modest t: small weight
                good = np.isin(blk, [k for k, v in enumerate(c["tb"]) if np.sign(v) == sgn]) | recent
                shrink, p0, knd = 0.6, 0.4, "weak"
            elif kind == "alive":                                # estimate on the blocks where the rule points the same way
                good = np.isin(blk, [k for k, v in enumerate(c["tb"]) if np.sign(v) == sgn]) | recent
                shrink, p0 = 0.8, 0.85
            else:
                good = np.isin(blk, [k for k, v in enumerate(c["tb"]) if abs(v) >= 2.5 and np.sign(v) == sgn])
                shrink, p0 = 1.0, 0.05
            mp = float(dret[m & p & good].mean()); ma = float(dret[m & ~p & good].mean())
            base = float(dret[m & good].mean())
            rules.append(dict(name=f"{c['cell']}@{FT.WD[c['wd']] if c['wd'] >= 0 else 'all'}", kind=knd, cell=c["cell"], wd=c["wd"],
                              m_present=round(shrink * (mp - base * 0), 1), m_absent=round(shrink * ma, 1), p0=p0,
                              t_full=round(c["t_full"], 1), t_recent=round(c["t_recent"], 1)))
    print("\n   selected day rules:")
    for r in rules: print(f"   {r['kind']:8s} {r['name']:22s} present {r['m_present']:+7.1f} bps/day, absent {r['m_absent']:+7.1f}  (t_full {r['t_full']}, t_recent {r['t_recent']}, p0 {r['p0']})")

    # ---------------------------------------------------------------- B. mean reversion
    print("\n== B. slow mean reversion (daily signals known before the open); corr-t with bar returns per block")
    bb = np.repeat(blk, 12); mr = {}
    for c in ("d_mom60", "d_sma200", "d_mom120", "d_sma50", "d_bbz50"):
        v = X[c].values; ok = np.isfinite(v)
        tb = [float(np.corrcoef(v[ok & (bb == k)], y[ok & (bb == k)])[0, 1] * np.sqrt((ok & (bb == k)).sum())) if (ok & (bb == k)).sum() > 200 else 0.0 for k in range(nb)]
        tf = float(np.corrcoef(v[ok], y[ok])[0, 1] * np.sqrt(ok.sum())); mr[c] = (tf, tb, float(np.nanpercentile(np.abs(v), 90)))
        print(f"   {c:9s} t_full {tf:5.1f}  tb " + " ".join(f"{x:5.1f}" for x in tb))
    lr = np.diff(np.log(h.close.values.reshape(nd, 12)[:, -1]))
    vr = {q: float(np.var(np.add.reduceat(lr[: len(lr) // q * q], np.arange(0, len(lr) // q * q, q))) / (q * np.var(lr))) for q in (20, 60, 120)}
    print("   variance ratios (1 = random walk, <1 = mean reverting):", {k: round(v, 2) for k, v in vr.items()})
    z = np.nanmean(np.vstack([X.d_mom60.values / mr["d_mom60"][2], X.d_sma200.values / mr["d_sma200"][2]]), axis=0)
    zz = np.where(np.isfinite(z), np.clip(z, -1, 1), 0.0); ok = np.isfinite(z)
    beta = beta_mr = float(np.polyfit(zz[ok], y[ok], 1)[0])     # bps per bar at saturation (negative = reverting)
    tz = float(np.corrcoef(zz[ok], y[ok])[0, 1] * np.sqrt(ok.sum()))
    tzr = float(np.corrcoef(zz[ok & np.repeat(recent, 12)], y[ok & np.repeat(recent, 12)])[0, 1] * np.sqrt((ok & np.repeat(recent, 12)).sum()))
    mr_dir = -1 if beta < 0 else 1
    # structural test: all three variance ratios on the same side of 1 and the fitted edge agrees; weight grows with the t-stat
    mr_on = (beta < 0 and vr[20] < 0.88 and vr[60] < 0.85 and vr[120] < 0.75) or (beta > 0 and vr[20] > 1.12 and vr[60] > 1.2 and vr[120] > 1.3 and tz > 2.5)
    mr_w = round(0.5 + 0.5 * min(1.0, abs(tz) / 2.5), 2) if mr_on else 0.0
    print(f"   combined z (mom60+sma200): edge {beta:+.2f} bps/bar at saturation, t_full {tz:.1f}, t_recent {tzr:.1f} -> {'ON (' + ('reversion' if mr_dir < 0 else 'trend') + f', weight {mr_w})' if mr_on else 'OFF'}")

    # ---------------------------------------------------------------- C. other rule families -> config entries
    bb_recent = np.repeat(recent, 12); hour = X.hour.values; ww = X.wd.values; ar = np.arange(N)

    def classify(tb, t_full, t_recent, n_recent, hi=4.0):
        cons = np.mean(np.sign([v for v in tb if v != 0]) == np.sign(t_full)) if any(v != 0 for v in tb) else 0
        if abs(t_full) >= 4.3 and cons >= 0.8 and abs(t_recent) >= 2.0 and np.sign(t_recent) == np.sign(t_full): return "alive", 0.85
        if abs(t_recent) >= hi and n_recent >= 10 and np.sign(tb[-1]) == np.sign(t_recent): return "fresh", 0.5
        if max(abs(v) for v in tb) >= 5.0 or abs(t_full) >= 6.0: return "dormant", 0.05
        return None, 0.0

    def est(v, mask_blocks, tb, kind, t_ref):                    # mean on the blocks that agree (alive), recent (fresh) or strong (dormant)
        sgn = np.sign(t_ref)
        if kind == "fresh": good = mask_blocks <= 1
        elif kind == "alive": good = np.isin(nb - 1 - mask_blocks, [k for k, x in enumerate(tb) if np.sign(x) == sgn]) | (mask_blocks <= 1)
        else: good = np.isin(nb - 1 - mask_blocks, [k for k, x in enumerate(tb) if abs(x) >= 2.5 and np.sign(x) == sgn])
        return float(v[good].mean()) * (1.0 if kind == "dormant" else 0.8) if good.sum() else 0.0

    print("\n== C. other families (calendar, intraday headlines, bar-level technicals). Only rules that pass are listed")
    cal_report = []
    # C1 weekday open-to-close  -> day rule with cell ALWAYS
    for w in range(5):
        m = wd == w; tb = [tstat(dret[m & (blk == k)]) for k in range(nb)]; tf, tr = tstat(dret[m]), tstat(dret[m & recent])
        cal_report.append((f"weekday {FT.WD[w]}", tf, tr))
        kind, p0 = classify(tb, tf, tr, int((m & recent).sum()))
        if kind and not any(r["wd"] == w and r["kind"] != "dormant" for r in rules):
            mm = est(dret[m], age[m], tb, kind, tf if kind != "fresh" else tr)
            rules.append(dict(name=f"ALWAYS@{FT.WD[w]}", kind=kind, cell="ALWAYS", wd=w, m_present=round(mm, 1), m_absent=0.0, p0=p0, t_full=round(tf, 1), t_recent=round(tr, 1)))
            print(f"   {kind:8s} weekday {FT.WD[w]} open-to-close {mm:+.1f} bps/day (t_full {tf:.1f}, t_recent {tr:.1f})")
    # C2 bar rules: weekday x hour and hour of day (expected bps for that one bar)
    bar_rules = []; bage = np.repeat(age, 12)
    for w in [-1] + list(range(5)):
        for hh in range(12):
            m = (hour == 8 + hh) & ((ww == w) if w >= 0 else True); v = y[m]; ag = bage[m]
            tb = [tstat(v[(nb - 1 - ag) == k]) for k in range(nb)]; tf, tr = tstat(v), tstat(v[ag <= 1])
            cal_report.append((f"{FT.WD[w] if w >= 0 else 'any day'} {8 + hh}:00 bar", tf, tr))
            kind, p0 = classify(tb, tf, tr, int((ag <= 1).sum()), hi=4.5)
            if kind in ("alive", "fresh"):
                mm = est(v, ag, tb, kind, tf if kind == "alive" else tr)
                bar_rules.append(dict(name=f"bar@{FT.WD[w] if w >= 0 else 'any'}{8 + hh}", kind=kind, wd=w, hour=8 + hh, m=round(mm, 2), p0=p0))
                print(f"   {kind:8s} {FT.WD[w] if w >= 0 else 'any day'} {8 + hh}:00 bar {mm:+.1f} bps (t_full {tf:.1f}, t_recent {tr:.1f})")
    # C3 intraday headlines: drift from the tradable bar to the day's close
    cs = np.concatenate([[0], np.cumsum(y)]); left = 20 - hour; fd = cs[np.minimum(ar + left, N)] - cs[ar]; intr_rules = []; intr_report = []
    for c in FT.CATS:
        for sn in ("pos", "neg"):
            p = X[f"n0_{c[:4]}_{sn}_int"].values > 0
            for w in [-1] + list(range(5)):
                m = p & ((ww == w) if w >= 0 else True)
                if m.sum() < 25: continue
                v = fd[m]; ag = bage[m]; tb = [tstat(v[(nb - 1 - ag) == k]) for k in range(nb)]; tf, tr = tstat(v), tstat(v[ag <= 1])
                intr_report.append((f"intraday {c[:4]}_{sn} {FT.WD[w] if w >= 0 else 'all'}", tf, tr))
                kind, p0 = classify(tb, tf, tr, int((ag <= 1).sum()), hi=4.5)
                if kind in ("alive", "fresh") and not any(q["cell"] == f"{c[:4]}_{sn}_int" and q["wd"] in (-1, w) for q in intr_rules):
                    mm = est(v, ag, tb, kind, tf if kind == "alive" else tr) / float(left[m].mean())
                    intr_rules.append(dict(name=f"{c[:4]}_{sn}_int@{FT.WD[w] if w >= 0 else 'all'}", kind=kind, cell=f"{c[:4]}_{sn}_int", wd=w, m_bar=round(mm, 2), p0=p0))
                    print(f"   {kind:8s} intraday {c[:4]}_{sn} {FT.WD[w] if w >= 0 else 'all'}: {mm:+.2f} bps/bar until the close (t_full {tf:.1f}, t_recent {tr:.1f})")
    # C4 bar-level technicals on returns with the selected day-rule drift removed (otherwise they echo the day rules)
    drift = np.zeros(nd)
    for r in rules:
        p = C[r["cell"]] if r["cell"] != "ALWAYS" else np.ones(nd, bool); m = (wd == r["wd"]) if r["wd"] >= 0 else np.ones(nd, bool)
        tbr = R[(R.cell == r["cell"]) & (R.wd == r["wd"])].tb.iloc[0] if r["cell"] != "ALWAYS" else [1] * nb
        on = np.isin(blk, [k for k, x in enumerate(tbr) if abs(x) >= 2.0]) if r["kind"] == "dormant" else np.ones(nd, bool)
        drift += np.where(m & on, np.where(p, r["m_present"], r["m_absent"]), 0.0)
    yres = y - np.repeat(drift, 12) / 12.0; lin_rules = []; tech_report = []
    for c, center in (("h_mom1", 0), ("h_mom3", 0), ("day_sofar", 0), ("ovn", 0), ("h_rsi14", 50), ("h_bbz20", 0), ("h_macdh", 0), ("h_mom12", 0)):
        v = X[c].values - center; ok = np.isfinite(v) & ((hour > 8) if c in ("day_sofar", "ovn") else True)
        sc = float(np.nanpercentile(np.abs(v[ok]), 90)); zc = np.clip(v / sc, -1, 1)
        ct = lambda m: float(np.corrcoef(zc[m], yres[m])[0, 1] * np.sqrt(m.sum())) if m.sum() > 100 else 0.0
        tb = [ct(ok & (bb == k)) for k in range(nb)]; tf, tr = ct(ok), ct(ok & bb_recent)
        tech_report.append((c, tf, tr, ct(ok & (bb == nb - 1))))
        kind, p0 = classify(tb, tf, tr, int((ok & bb_recent).sum()), hi=4.5)
        if kind in ("alive", "fresh"):
            m = ok & (bb_recent if kind == "fresh" else np.ones(N, bool)); beta = float(np.polyfit(zc[m], yres[m], 1)[0]) * 0.8
            lin_rules.append(dict(name=f"lin:{c}", kind=kind, feat=c, center=center, scale=round(sc, 3), beta=round(beta, 3), intraday_only=c in ("day_sofar", "ovn"), p0=p0))
            print(f"   {kind:8s} technical {c}: {beta:+.2f} bps/bar at saturation (t_full {tf:.1f}, t_recent {tr:.1f})")
    print("   strongest candidates that did NOT pass (for the eye):")
    for nm, tf, tr in sorted(cal_report + intr_report, key=lambda r: -max(abs(r[1]), abs(r[2])))[:5]: print(f"      {nm:28s} t_full {tf:5.1f} t_recent {tr:5.1f}")
    for nm, tf, tr, tl in tech_report: print(f"      technical {nm:10s} t_full {tf:5.1f} t_recent {tr:5.1f} t_last {tl:5.1f}  (day-rule drift removed)")

    # ---------------------------------------------------------------- D. sizing + bar-level simulation per block
    def edges(include_dormant=False):
        e = np.zeros(N)
        for r in rules:
            if r["kind"] == "dormant" and not include_dormant: continue
            p = C[r["cell"]] if r["cell"] != "ALWAYS" else np.ones(nd, bool); m = (wd == r["wd"]) if r["wd"] >= 0 else np.ones(nd, bool)
            wgt = 1.0 if include_dormant else r["p0"]
            e += np.repeat(np.where(m, np.where(p, r["m_present"], r["m_absent"]), 0.0), 12) / 12.0 * wgt
        for r in bar_rules: e += np.where((hour == r["hour"]) & ((ww == r["wd"]) if r["wd"] >= 0 else True), r["m"] * r["p0"], 0.0)
        for r in intr_rules:
            act = (X["n0_" + r["cell"]].values + X["nd_" + r["cell"]].values) > 0
            e += np.where(act & ((ww == r["wd"]) if r["wd"] >= 0 else True), r["m_bar"] * r["p0"], 0.0)
        for r in lin_rules:
            v = np.clip((X[r["feat"]].values - r["center"]) / r["scale"], -1, 1); v = np.where(np.isfinite(v), v, 0.0)
            e += np.where((hour > 8) | (not r["intraday_only"]), r["beta"] * v * r["p0"], 0.0)
        return e
    mr_bar = (abs(beta_mr) * mr_dir * zz * mr_w) if mr_on else np.zeros(N)
    e_alive = edges(False); tot = e_alive + mr_bar
    ref = float(np.percentile(np.abs(tot[bb_recent]), 90)) * 12 if np.abs(tot).max() > 0 else 1.0
    lots_per_bp = 10.0 / max(ref, 1e-9)                          # 90th pct of |expected edge per day| -> 10 lots
    cap = 18; px = np.concatenate([[h.open.iloc[0]], h.close.values[:-1]])
    def sim(e):
        lots = np.clip(np.round(e * 12 * lots_per_bp), -cap, cap)
        for i in range(1, N):                                    # same hysteresis as the bot: ignore 1-lot wiggles
            if abs(lots[i] - lots[i - 1]) <= 1 and lots[i] * lots[i - 1] > 0: lots[i] = lots[i - 1]
        expo = lots * 25 * px / 1e6; tr = np.abs(np.diff(expo, prepend=0)); pnl = expo * y - tr * 2.5
        return [float(pnl[bb == k].mean() / pnl[bb == k].std() * ANN) if pnl[bb == k].std() > 0 else 0.0 for k in range(nb)], lots
    print(f"\n== D. strategy simulation per block (after 2.5 bps/side), lots = {lots_per_bp:.3f} x expected edge per day (bps), cap {cap}")
    for nm, e in (("rules at their prior weights", e_alive), ("mean reversion", mr_bar), ("rules + MR  [what the bot starts with]", tot), ("all incl. dormant at full size (hindsight)", edges(True) + mr_bar)):
        s_, lots = sim(e); print(f"   {nm:42s} SR/block " + " ".join(f"{v:5.2f}" for v in s_) + f" | last2 {np.mean(s_[-2:]):.2f}")
    s, lots = sim(tot); lb = bb == nb - 1; flips = int((np.diff(np.sign(lots[lb])) != 0).sum())
    print(f"   last block: position sign changes {flips} (need >= 8 completed trades), mean |lots| {np.abs(lots[lb]).mean():.1f}, max change in one bar {int(np.abs(np.diff(lots[lb])).max())} lots, lots traded {int(np.abs(np.diff(lots[lb])).sum())}")
    cfg = dict(source=str(folder), created=time.strftime("%Y-%m-%d %H:%M:%S"), sigma_day=round(sigma, 1), lots_per_bp=round(lots_per_bp, 4), cap=cap,
               mr=dict(on=bool(mr_on), dir=int(mr_dir), edge_bar=round(abs(beta_mr) * mr_w, 3), weight=mr_w, mom60=round(mr["d_mom60"][2], 1), sma200=round(mr["d_sma200"][2], 1)),
               day_rules=rules, bar_rules=bar_rules, intraday_rules=intr_rules, linear_rules=lin_rules, sim_sr_last2=round(float(np.mean(s[-2:])), 2))
    out = Path(out) if out else HERE / "config.json"
    out.write_text(json.dumps(cfg, indent=1)); print(f"\n   config written to {out}  [{time.time() - t0:.1f}s]")
    return cfg


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
