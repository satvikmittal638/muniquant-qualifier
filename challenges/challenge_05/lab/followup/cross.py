"""Challenge 5 only. Build rules from the information known at each opening."""

from itertools import combinations

import numpy as np
import pandas as pd

from ..extensions.paths import fast, inputs
from .prelaunch import OUT

OFFSET = 1056
TOPICS = ["INVE", "MACR", "PHYS", "TRAD", "SUPP", "ENER", "PROD", "GEOP", "ANAL"]
DEFAULT = {"INVE": 0.4, "MACR": -0.4, "PHYS": -0.4, "TRAD": 0.4}


def sign(x, cut=0):
    return np.where(np.abs(x) > cut, np.sign(x), 0).astype(np.int8)


def dictionary(x):
    n = x.n.sort_values("timestamp").copy()
    n["day"] = n.tradable_from_bar.dt.normalize()
    n["topic"] = n.category.str[:4]
    n["v"] = np.where(n.sentiment == "positive", 1, -1)
    n["impulse"] = (n.v * n.strength * 1000).round().astype(int)
    n["hits"] = 1
    idx = x.day.index

    def frame(g, col="impulse", method="sum"):
        y = g.groupby(["day", "topic"])[col].agg(method).unstack(fill_value=0)
        return y.reindex(index=idx, columns=TOPICS, fill_value=0)

    head = n[n.window != "intraday"]
    intra = frame(n[n.window == "intraday"]).shift(1, fill_value=0) / 1000
    raw = frame(head) / 1000
    evening = frame(head[head.window == "after_close"]) / 1000
    morning = frame(head[head.window == "pre_open"]) / 1000
    early = frame(head, method="first") / 1000
    late = frame(head, method="last") / 1000
    count = frame(head, "v")
    gross = frame(head, "hits")
    pos = frame(head[head.v == 1], "hits")
    neg = frame(head[head.v == -1], "hits")
    strong = frame(head[head.strength >= 0.65], "v")
    ref = pd.Series({k: DEFAULT.get(k, 0.0) for k in TOPICS})
    surprise = raw - ref
    d = x.day
    p = pd.Series(x.price[::12], index=idx)
    vol = x.vol
    hr = pd.Series(x.price)
    states = {}
    base = {}
    gate = {}
    parents = {}
    for j in [1, 2, 3, 5, 10, 20, 60]:
        v = np.nan_to_num(1e4 * np.log(p / p.shift(j)))
        states[f"price{j}d"] = sign(v)
        states[f"shock{j}d"] = sign(v, 100 * np.sqrt(j))
    for j in [1, 3, 6, 24, 60]:
        v = np.nan_to_num((1e4 * np.log(hr / hr.shift(j))).values[::12])
        states[f"price{j}h"] = sign(v)
    for k, v in states.items():
        base[k] = v
        gate[k + "+"] = v > 0
        gate[k + "-"] = v < 0
    for name, v in [
        ("quiet", vol <= 40),
        ("loud", vol > 40),
        ("accelerating", vol > np.roll(vol, 5)),
        ("new_week", idx.dayofweek == 0),
        ("near_weekend", idx.dayofweek >= 3),
        ("trend", states["price1d"] == states["price5d"]),
        ("turn", states["price1d"] != states["price5d"]),
        ("full_batch", gross.sum(axis=1) >= 12),
        ("missing", d.score != 0),
        ("no_missing", d.score == 0),
    ]:
        gate[name] = np.asarray(v)
    base["missing"] = sign(d.score)
    base["missing_no_thu"] = x.mh.astype(np.int8)
    for t in TOPICS:
        offset = DEFAULT.get(t, 0.0)
        s = surprise[t]
        group = {
            "net": sign(raw[t]),
            "count": sign(count[t]),
            "strength": sign(s, 0.25),
            "tail": sign(s, 0.75),
            "above_normal": sign(s, 0.5),
            "persistence": sign(s) * ((morning[t] * evening[t] > 0).to_numpy()),
            "first": sign(early[t]),
            "last": sign(late[t]),
            "strong": sign(strong[t]),
            "pre": sign(morning[t]),
            "after": sign(evening[t]),
            "rotation": sign(morning[t] - evening[t], 0.25),
            "yesterday": sign(intra[t]),
            "change": sign(s - s.shift().fillna(0), 0.4),
            "outlier": sign(s - s.rolling(20).mean().shift().fillna(0), 0.6),
            "reversal": sign(late[t]) * ((early[t] * late[t] < 0).to_numpy()),
            "dominance": sign(s) * np.asarray((abs(s) > 0.5) & (gross[t] >= 2)),
            "path": sign(intra[t] + s, 0.45),
            "two_day": sign(s + s.shift().fillna(0), 0.75),
            "weighted_latest": sign(0.65 * morning[t] + 0.35 * evening[t] - 0.5 * offset, 0.2),
        }
        for key, a in group.items():
            name = f"{t}.{key}"
            base[name] = a
            if key in ("net", "strength", "pre", "after", "yesterday", "tail", "last"):
                parents[name] = a
        for key, a in [
            ("both", (pos[t] > 0) & (neg[t] > 0)),
            ("empty", gross[t] == 0),
            ("mixed", abs(s) < 0.25),
            ("extreme", abs(s) > 0.5),
            ("plus", s > 0),
            ("minus", s < 0),
            ("strong", strong[t] != 0),
        ]:
            gate[f"{t}.{key}"] = np.asarray(a)
    # Economic hypotheses use the feed's labels. Allow an opposite polarity in training.
    for k, expr in {
        "supply_pressure": surprise.SUPP + surprise.ENER - surprise.PROD,
        "demand_pressure": surprise.PHYS + surprise.MACR + surprise.TRAD,
        "tightness": surprise.PHYS - surprise.INVE - surprise.PROD,
        "stock_disruption": surprise.INVE + surprise.SUPP,
        "flow": surprise.INVE + surprise.PROD - surprise.PHYS,
        "macro_trade": surprise.MACR + surprise.TRAD,
        "transport": surprise.GEOP + surprise.TRAD + surprise.SUPP,
        "production_cost": surprise.ENER - surprise.PROD,
        "stock_surprise": morning.INVE - 0.4 - evening.INVE,
        "analyst_revision": late.ANAL + morning.MACR - evening.MACR,
    }.items():
        for level in [0.3, 0.8, 1.2]:
            base[f"{k}@{level}"] = sign(expr, level)
    return base, gate, parents


def catalog(x):
    base, gate, parents = dictionary(x)
    data = []
    labels = []
    families = []
    seen = set()

    def add(name, v, fam):
        # Deduplication and support eligibility use the first fit period exclusively.
        z = np.asarray(v[OFFSET:], np.int8)
        if np.count_nonzero(z[:170]) < 12:
            return
        key = z[:170].tobytes()
        if key in seen or (-z[:170]).tobytes() in seen:
            return
        seen.add(key)
        data.append(z)
        labels.append(name)
        families.append(fam)

    for k, v in base.items():
        add(k, v, "single")
    for k, v in base.items():
        for g, mask in gate.items():
            add(k + " if " + g, v * mask, "gated")
    for (i, u), (j, v) in combinations(parents.items(), 2):
        if i[:4] == j[:4]:
            continue
        add(i + " × " + j, u * v, "product")
        for phrase, flag in [(" agrees ", v == u), (" opposes ", v == -u)]:
            r = u * flag
            if np.count_nonzero(r[OFFSET : OFFSET + 170]) < 12:
                continue
            name = i + phrase + j
            add(name, r, "pair")
            for cond in [
                "quiet",
                "loud",
                "trend",
                "turn",
                "price1d+",
                "price1d-",
                "price5d+",
                "price5d-",
                "missing",
                "no_missing",
            ]:
                add(name + " if " + cond, r * gate[cond], "triple")
    return pd.DataFrame(dict(feature=labels, family=families)), np.ascontiguousarray(
        data, dtype=np.float32
    )


def score(g, move, px):
    cash = move * px
    costs = px * 0.0005
    result = g @ cash
    squares = (g * g) @ (cash**2)
    cost = abs(g) @ costs
    return (abs(result) - cost) / np.sqrt(squares + 1e-9), np.sign(result)


def choose(g, fit_end, move, px):
    train = g[:, :fit_end].copy()
    sr, d = score(train, move[:fit_end], px[:fit_end])
    halves = []
    for part in np.array_split(np.arange(fit_end), 2):
        z, a = score(train[:, part], move[part], px[part])
        halves.append(np.where(a == d, z, -np.inf))
    robust = sr + 0.5 * np.minimum(*halves)
    # Never select a sign from the evaluation period.
    robust[(np.minimum(*halves) < 0) | (np.count_nonzero(train, axis=1) < fit_end * 0.09)] = -np.inf
    order = np.argsort(-robust)
    have = []
    for j in order[:1200]:
        if not np.isfinite(robust[j]):
            break
        if have:
            refs = train[have]
            if (
                abs(refs @ train[j])
                > 0.63 * np.linalg.norm(refs, axis=1) * np.linalg.norm(train[j])
            ).any():
                continue
        have.append(j)
        if len(have) >= 12:
            break
    return have, d, robust


def main():
    x = inputs()
    meta, g = catalog(x)
    print(meta.family.value_counts())
    meta.to_csv(OUT / "cross_library.csv", index=False)
    px = x.price[OFFSET * 12 :: 12]
    rows = []
    decisions = []
    best = []
    for h in (1, 3, 12):
        end = x.b.close.values[OFFSET * 12 + h - 1 :: 12]
        move = end / px - 1
        for start in range(170, 510, 34):
            have, d, z = choose(g, start, move, px)
            train = g[have, :start] * d[have, None]
            pred = g[have, start : start + 34] * d[have, None]
            dates = x.day.index[OFFSET + start : OFFSET + start + 34]
            for j, m in enumerate(have):
                rows.append(
                    dict(
                        h=h,
                        cutoff=dates[0],
                        rank=j + 1,
                        name=meta.feature.iat[m],
                        family=meta.family.iat[m],
                        side=d[m],
                        train_score=z[m],
                        next_gross=(pred[j] @ move[start : start + 34]) * 10000,
                        events=np.count_nonzero(pred[j]),
                    )
                )
            for count in [1, 5, 12]:
                norm = np.maximum(0.35, (train[:count] ** 2).mean(1) ** 0.5)
                vote = (pred[:count] / norm[:, None]).mean(0)
                for dt, val in zip(dates, vote, strict=True):
                    decisions.append(dict(day=dt, h=h, k=count, vote=val))
        # Freeze each training winner after 340 days and show all next 170 days.
        have, d, z = choose(g, 340, move, px)
        for j in have:
            q = g[j, 340:] * d[j]
            q[0] = 0
            target = np.where(np.arange(12)[None, :] < h, q[:, None], 0).ravel()
            pnl = fast(x, (OFFSET + 340) * 12, target)[2].reshape(170, 12).sum(1)
            best.append(
                dict(
                    h=h,
                    name=meta.feature.iat[j],
                    family=meta.family.iat[j],
                    side=d[j],
                    rank=have.index(j) + 1,
                    train_score=z[j],
                    n=np.count_nonzero(q),
                    net=pnl.sum(),
                    wins=sum(pnl > 0),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "cross_fits.csv", index=False)
    pd.DataFrame(decisions).to_csv(OUT / "cross_votes.csv", index=False)
    df = pd.DataFrame(best)
    df.to_csv(OUT / "cross_frozen.csv", index=False)
    print(df.query("rank<=4").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
