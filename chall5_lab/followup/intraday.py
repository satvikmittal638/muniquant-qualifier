"""Intraday tests: event agreement, price disagreement, delayed responses."""

import numpy as np
import pandas as pd

from ..extensions.paths import fast, inputs, metrics
from ..extensions.priority import NAME
from ..extensions.search import STARTS, candidates, context
from .cross import DEFAULT, OFFSET, TOPICS, sign
from .prelaunch import OUT


def batch(x):
    raw = x.n.copy()
    raw["topic"] = raw.category.str[:4]
    raw["s"] = raw.strength * np.where(raw.sentiment == "positive", 1, -1)
    raw["vote"] = np.sign(raw.s)
    r = raw.groupby(["tradable_from_bar", "topic"])

    def pivot(z):
        return z.unstack(fill_value=0).reindex(index=x.b.index, columns=TOPICS, fill_value=0)

    impulse = pivot(r.s.sum())
    v = pivot(r.vote.sum())
    total = pivot(r.size())
    return impulse, v, total


def signals(x):
    n, v, z = batch(x)
    idx = x.b.index
    hour = idx.hour.to_numpy()
    ret = np.zeros(len(idx))
    ret[1:] = np.log(x.price[1:] / x.price[:-1]) * 10000
    session = 1e4 * np.log(x.price / x.price[::12].repeat(12))
    y = np.r_[0, 0, 0, 1e4 * np.log(x.price[3:] / x.price[:-3])]
    raw = {}
    gates = {}
    orig = {}
    for tag, vec in [("last", ret), ("three", y), ("session", session)]:
        raw[tag] = sign(vec)
        raw[tag + ".big"] = sign(vec, 40 if tag == "last" else 75)
        gates[tag + ".up"] = vec > 0
        gates[tag + ".down"] = vec < 0
        gates[tag + ".big"] = abs(vec) > (40 if tag == "last" else 75)
    gates["early"] = hour <= 11
    gates["middle"] = (hour >= 12) & (hour <= 15)
    gates["late"] = hour >= 16
    gates["quiet"] = np.repeat(x.vol <= 40, 12)
    gates["loud"] = np.repeat(x.vol > 40, 12)
    gates["no_items"] = z.sum(axis=1).values == 0
    gates["cluster"] = z.sum(axis=1).values >= 2
    gates["fresh"] = z.sum(axis=1).values == 1
    for t in TOPICS:
        orig[t] = n[t].to_numpy()
    orig["consumption"] = orig["MACR"] + orig["PHYS"] + orig["TRAD"]
    orig["constraints"] = orig["ENER"] + orig["SUPP"] - orig["PROD"]
    orig["tight"] = orig["PHYS"] - orig["INVE"] - orig["PROD"]
    orig["policy"] = orig["TRAD"] + orig["GEOP"] + orig["MACR"]
    orig["physical"] = orig["INVE"] + orig["SUPP"] + orig["PROD"]
    orig["all"] = n.sum(axis=1).to_numpy()
    for t, a in orig.items():
        previous = a.reshape(-1, 12).copy()
        previous[:, 0] -= DEFAULT.get(t, 0.0)
        start = previous[:, 0].repeat(12)
        lag = (previous.cumsum(1) - previous).ravel()
        raw[t + ".today"] = sign(lag, 0.5)
        raw[t + ".event"] = sign(a)
        raw[t + ".strong"] = sign(a, 0.55)
        raw[t + ".confirm_prior"] = sign(a) * (a * lag > 0)
        raw[t + ".reverse_prior"] = sign(a) * (a * lag < 0)
        raw[t + ".repeat_open"] = sign(a) * (a * start > 0)
        raw[t + ".dispute_open"] = sign(a) * (a * start < 0)
        raw[t + ".surprise"] = sign(a - lag, 0.35) * (a != 0)
        if t in v:
            raw[t + ".count"] = sign(v[t])
        for tag, move in [("last", ret), ("session", session), ("recent", y)]:
            raw[t + ".aligned_" + tag] = sign(a) * (a * move > 0)
            raw[t + ".contrary_" + tag] = sign(a) * (a * move < 0)
    gates["bull_open"] = np.repeat(x.mh > 0, 12)
    gates["bear_open"] = np.repeat(x.mh < 0, 12)
    raw["missing"] = np.repeat(x.mh, 12).astype(np.int8)
    raw["inventory"] = np.repeat(sign(x.w.INVE - 400, 0.5), 12)
    raw["inventory.tail"] = np.repeat(sign(x.w.INVE - 400, 0.999), 12)
    identities = []
    rows = []
    seen = set()
    for name, a in raw.items():
        for g, mask in [("all", True), *gates.items()]:
            z = (a * mask * (hour != 8))[OFFSET * 12 :].astype(np.int8)
            if np.count_nonzero(z[:2040]) < 20:
                continue
            same = z[:2040].tobytes()
            if same in seen or (-z[:2040]).tobytes() in seen:
                continue
            seen.add(same)
            identities.append(name + " | " + g)
            rows.append(z)
    return identities, np.stack(rows)


def hold(raw, length):
    # Entries first eligible now, expire after length hours or at day end, ignore intermediate changes.
    raw = raw.reshape(len(raw), -1, 12)
    pos = np.zeros_like(raw)
    remain = np.zeros(raw.shape[:2], dtype=int)
    for h in range(1, 12):
        keep = remain > 0
        pos[:, :, h] = np.where(keep, pos[:, :, h - 1], raw[:, :, h])
        remain = np.where(keep, remain - 1, np.where(raw[:, :, h] != 0, length - 1, 0))
    return pos.reshape(len(raw), -1)


def main():
    x = inputs()
    names, sig = signals(x)
    print(len(names), "distinct rules per holding time")
    n = len(names)
    p = x.price[OFFSET * 12 :]
    change = x.b.close.to_numpy()[OFFSET * 12 :] - p
    ctx = context(x)
    incumbent = [candidates(ctx, j * 12, j * 12 + 2040)[NAME] for j in STARTS]
    tests = []
    top = []
    for duration in [1, 3, 6, 11]:
        q = hold(sig, duration)
        # Every flat-to-flat daily path incurs entry, exit and internal position changes.
        gross = (q * change * 25).reshape(n, 510, 12).sum(2)
        fee = (abs(np.diff(q, axis=1, prepend=0)) * (p * 25 * 0.00025)).reshape(n, 510, 12).sum(2)
        # Exit cost booked at each next open. Charge the training cutoff exit separately.
        for fit in [170, 340]:
            sl = slice(0, fit)
            gross_fit = gross[:, sl].sum(1)
            side = np.sign(gross_fit)
            cost = fee[:, sl].sum(1) + abs(q[:, fit * 12 - 1]) * p[fit * 12] * 25 * 0.00025
            stat = (abs(gross_fit) - cost) / np.sqrt((gross[:, sl] ** 2).sum(1) + 1e-8)
            choices = np.argsort(-stat)
            choice = []
            for j in choices:
                if len(choice) >= 12:
                    break
                if stat[j] <= 0:
                    break
                if np.count_nonzero(gross[j, sl]) < fit * 0.12:
                    continue
                ref = gross[choice, sl]
                if (
                    choice
                    and (
                        abs(ref @ gross[j, sl])
                        > 0.6 * np.linalg.norm(ref, axis=1) * np.linalg.norm(gross[j, sl])
                    ).any()
                ):
                    continue
                choice.append(j)
            s = (OFFSET + fit) * 12
            picks = q[choice, fit * 12 : (fit + 170) * 12] * side[choice, None]
            for rank, k in enumerate(choice):
                perf = metrics(*fast(x, s, picks[rank]))
                top.append(
                    dict(
                        hold=duration,
                        fit=fit,
                        rank=rank + 1,
                        name=names[k],
                        side=side[k],
                        train_stat=stat[k],
                        **perf,
                    )
                )
            for size in [1, 5, 12]:
                if len(choice) < size:
                    continue
                for needed in [1] if size == 1 else [1, 2]:
                    consensus = picks[:size].sum(0)
                    stand = np.where(abs(consensus) >= needed, np.sign(consensus), 0)
                    base = incumbent[fit // 170]
                    base_sr = metrics(*fast(x, s, base))["sharpe"]
                    for method, trial in [
                        ("alone", stand),
                        ("if_flat", np.where(base != 0, base, stand)),
                        ("veto", np.where(base * stand < 0, 0, base)),
                    ]:
                        m = metrics(*fast(x, s, trial))
                        tests.append(
                            dict(
                                hold=duration,
                                fit=fit,
                                top=size,
                                minimum=needed,
                                method=method,
                                delta=m["sharpe"] - base_sr,
                                late_sr=metrics(*fast(x, s, trial, 2.5, 1))["sharpe"],
                                **m,
                            )
                        )
    pd.DataFrame(top).to_csv(OUT / "intraday_top.csv", index=False)
    df = pd.DataFrame(tests)
    df.to_csv(OUT / "intraday.csv", index=False)
    g = (
        df.groupby(["method", "hold", "top", "minimum"])
        .agg(
            worst=("sharpe", "min"),
            min_delta=("delta", "min"),
            min_trades=("trades", "min"),
            min_lag=("late_sr", "min"),
        )
        .reset_index()
    )
    print(g.groupby("method").size())
    for k in ["alone", "if_flat", "veto"]:
        print(
            g[g.method == k]
            .sort_values("worst" if k == "alone" else "min_delta", ascending=False)
            .head(3)
            .round(3)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
