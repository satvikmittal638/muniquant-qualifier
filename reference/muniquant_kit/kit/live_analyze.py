"""After (or during) a live session: python -P live_analyze.py <history folder> <logs/tag>
Rebuilds the live bars from the tick log and checks which rules held in the live session."""
import sys, json, numpy as np, pandas as pd, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent)); import features as FT, bot
hist, tag = sys.argv[1], Path(sys.argv[2])
book = bot.Book(hist); n_hist = len(book.ts)
ticks = [json.loads(l) for l in open(tag / "ticks.jsonl", encoding="utf-8")]
nt = 0
for m in ticks:
    if m.get("type") == "snapshot": book.add_news(m.get("news"))
    if m.get("type") == "tick":
        book.add_news(m.get("news")); nt += book.add_bar(m.get("step"), m.get("mid"), (m.get("qualifier") or {}).get("bar"))
print(f"live bars {nt}, live headlines {len(book.news)}, last step {book.last_step}")
bot.TAIL_DAYS = 10 ** 6
ts = book.ts[: n_hist + (book.last_step + 1) // 12 * 12]; cl = book.close[: len(ts)]
nw = pd.concat([pd.read_csv(Path(hist) / "news.csv", parse_dates=["tradable_from_bar"])[["tradable_from_bar", "category", "sentiment", "window", "strength"]], pd.DataFrame(book.news)], ignore_index=True)
X = FT.build(pd.DatetimeIndex(ts), np.asarray(cl, float), book.first_open, nw)
L = X.iloc[n_hist:]; y = L.y.values; nd = len(y) // 12
if nd < 3: sys.exit("too few live days yet")
Y = y.reshape(nd, 12); dret = Y.sum(1); wd = L.wd.values.reshape(nd, 12)[:, 0]
print(f"live days {nd}: buy&hold {y.sum():.0f} bps, bar sd {y.std():.1f}, day sd {dret.std():.0f}")
g = lambda nm: L["n0_" + nm].values.reshape(nd, 12)[:, 0] > 0
def welch(a, b):
    if len(a) < 3 or len(b) < 3: return 0.0
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
print("--- known rules in the live session (present mean / absent mean / n / Welch t)")
for nm, w in (("INVE_neg_pre", -1), ("PROD_pos_aft", -1), ("ENER_pos_pre", 4), ("SUPP_pos_aft", 3)):
    p = g(nm); m = (wd == w) if w >= 0 else np.ones(nd, bool); a, b = dret[m & p], dret[m & ~p]
    print(f"   {nm:13s} {FT.WD[w] if w >= 0 else 'all'}: present {a.mean() if len(a) else 0:7.1f} (n={len(a)})  absent {b.mean() if len(b) else 0:7.1f} (n={len(b)})  t {welch(a, b):5.1f}")
z = np.nanmean(np.vstack([L.d_mom60.values / 1548, L.d_sma200.values / 1479]), axis=0)
print(f"   mean reversion z: corr-t with next bar {np.corrcoef(z, y)[0, 1] * np.sqrt(len(y)):.1f}; mean z {z.mean():+.2f}")
print("--- scan of the live session alone: weekday x overnight cell, top |t|")
rows = []
for c in FT.CATS:
    for s in ("pos", "neg"):
        for wn in ("pre", "aft"):
            p = g(f"{c[:4]}_{s}_{wn}")
            for w in [-1] + list(range(5)):
                m = (wd == w) if w >= 0 else np.ones(nd, bool); a, b = dret[m & p], dret[m & ~p]
                if len(a) >= 4 and len(b) >= 4: rows.append((f"{c[:4]}_{s}_{wn}", FT.WD[w] if w >= 0 else "all", len(a), len(b), a.mean(), b.mean(), welch(a, b)))
R = pd.DataFrame(rows, columns=["cell", "wd", "n_pres", "n_abs", "mean_pres", "mean_abs", "t"])
print(f"   {len(R)} tests"); print(R.reindex(R.t.abs().sort_values(ascending=False).index).head(12).round(1).to_string())
print("--- weekday open-to-close (mean bps, t):", [(FT.WD[w], round(float(dret[wd == w].mean()), 0), round(float(dret[wd == w].mean() / dret[wd == w].std() * np.sqrt((wd == w).sum())), 1)) for w in range(5)])
print("--- hour-of-day mean bps:", np.round(Y.mean(0), 1).tolist())
hour = L.hour.values
for c in ("h_mom1", "day_sofar"):
    v = L[c].values; ok = np.isfinite(v) & (hour > 8 if c == "day_sofar" else True); print(f"--- bar-level {c}: corr-t {np.corrcoef(v[ok], y[ok])[0, 1] * np.sqrt(ok.sum()):.1f}")
L.to_pickle(tag / "live_X.pkl")
# our own performance from the decision log
dec = [json.loads(l) for l in open(tag / "decisions.jsonl", encoding="utf-8")]
fills = [d for d in dec if d.get("ev") == "fill"]; errs = [d for d in dec if d.get("ev") == "order_error"]; ds = [d for d in dec if d.get("ev") == "decide"]
if fills:
    ms = np.array([f["ms"] for f in fills]); print(f"--- execution: {len(fills)} fills, order latency ms median {np.median(ms):.0f} p95 {np.percentile(ms, 95):.0f} max {ms.max():.0f}; errors {len(errs)}")
if ds:
    ms = np.array([d["ms"] for d in ds]); lag = np.array([d["target"] != d["pos"] for d in ds]); print(f"--- decisions {len(ds)}: compute ms median {np.median(ms):.0f} p95 {np.percentile(ms, 95):.0f} max {ms.max():.0f}")
for d in dec:
    if d.get("ev") in ("final",): print("--- final:", d)
if errs: print("--- first errors:", errs[:3])
