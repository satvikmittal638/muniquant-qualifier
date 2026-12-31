"""Does advance knowledge of likely morning news improve trading? No within-batch ordering."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .links import links
from .plots import colors, plt
from .policy import RULE
from .search import paths, sr
from .tapes import OUT, books


def features(b, n, f, h):
    # Row d predicts the following opening, with the last usable close at hour h-1 on d.
    early = n[n.tradable_from_bar.dt.hour <= h].copy()
    early["id"] = (
        early.category.str[:4]
        + "_"
        + early.window.str[:3]
        + np.where(early.sentiment == "positive", "+", "-")
    )
    early["date"] = early.tradable_from_bar.dt.normalize()

    def entries(events):
        return (
            events.groupby(["date", "id"])
            .size()
            .unstack(fill_value=0)
            .reindex(index=f.index, columns=f.columns, fill_value=0)
        )

    news = entries(early)
    major = news.filter(regex="INVE|ENER|SUPP|TRAD|GEOP")
    count = early.groupby("date").strength.agg(["sum", "max", "mean", "size"]).reindex(f.index)
    late = entries(early[early.tradable_from_bar.dt.hour > h - 3]).filter(regex="int")
    flags = news.clip(upper=1)
    news = pd.concat(
        [
            flags,
            major.add_prefix("n"),
            count,
            late.add_prefix("late"),
            flags.shift().add_prefix("lag"),
            flags.rolling(5).mean().add_prefix("week"),
        ],
        axis=1,
    )
    now = np.arange(h - 8, len(b), 12)
    px = pd.DataFrame(index=f.index)
    for k in [1, 2, 4, h - 8, 12, 24, 60, 120, 240, 600]:
        px[f"move{k}"] = b.open.pct_change(k).values[now]
        px[f"vol{k}"] = b.open.pct_change().rolling(k).std(ddof=0).values[now]
        px[f"activity{k}"] = b.volume_lots.shift().rolling(k).mean().values[now]
    for j in range(h - 8):
        px[f"bar{j}"] = (b.close / b.open - 1).values[j::12]
    for i in range(5):
        px[f"weekday{i}"] = (f.index.dayofweek == i).astype(int)
    return {
        name: frame.shift(1).fillna(0).values
        for name, frame in [("news", news), ("price", px), ("both", pd.concat([news, px], axis=1))]
    }


def labels(f):
    m, p, j = [f[k].gt(0) for k in ("INVE_pre-", "INVE_pre+", "INVE_aft+")]

    def signed(cat):
        return np.sign(sum(f[cat + "_" + w + "+"] - f[cat + "_" + w + "-"] for w in ("pre", "aft")))

    gt = signed("GEOP") * signed("TRAD")
    return pd.DataFrame(
        dict(
            negative=m,
            positive=p,
            both=m & p,
            neither=~(m | p),
            revision=j,
            policy=gt != 0,
            agree=gt > 0,
            clash=gt < 0,
        )
    ).astype(int)


def fit(x, y, forests):
    start = 376
    out = np.full(y.shape, np.nan)
    baseline = out.copy()
    for i in range(start, len(y), 170):
        # First 51 rows are warmup. Opening of day i-1 was observed by the decision time.
        prior = y[51:i]
        baseline[i : i + 170] = prior.mean(axis=0)
        scaler = StandardScaler().fit(x[51:i])
        train = scaler.transform(x[51:i])
        test = scaler.transform(x[i : i + 170])
        if forests:
            model = ExtraTreesClassifier(
                n_estimators=200,
                min_samples_leaf=16,
                max_features="sqrt",
                random_state=241,
                n_jobs=1,
            )
            model.fit(train, prior)
            out[i : i + 170] = np.stack([p[:, 1] for p in model.predict_proba(test)], axis=1)
        else:
            for j in range(y.shape[1]):
                model = LogisticRegression(C=0.001, solver="lbfgs", max_iter=500)
                model.fit(train, prior[:, j])
                out[i : i + 170, j] = model.predict_proba(test)[:, 1]
    return out, baseline


def trading(b, ps, side, h):
    # A position formed at h on d is based on the forecast for d+1.
    z = np.roll(side, -1)
    z[-1] = 0
    z[35::170] = 0  # no position can carry past settlement
    before = np.zeros((len(z), 12), dtype=int)
    before[:, h - 8 :] = z[:, None]
    mask = before != 0
    bot = ps[RULE].reshape(-1, 12)
    overlay = np.where(mask, before, bot)
    first = np.roll(z, 1)
    carry = overlay.copy()
    carry[:, 0] = np.where(first != 0, first, bot[:, 0])
    direct = side.repeat(12)
    return {
        "pre_only": before.ravel(),
        "forecast_day": direct,
        "replace_late": overlay.ravel(),
        "hold_first": carry.ravel(),
    }


def report():
    records = []
    profit = []
    details = []
    for name, args in books().items():
        b, n, f, r = args
        y = labels(f)
        ps = links(*args)

        def save(rule, h, plans, b=b, name=name):
            mat = np.stack(list(plans.values()))
            for case, fee, delay in [("base", 2.5, 0), ("stress", 5, 1)]:
                z = paths(b, mat, fee, delay)
                for k, zz in zip(plans, z, strict=True):
                    profit.append(
                        dict(
                            tape=name,
                            hour=h,
                            model=rule,
                            strategy=k,
                            case=case,
                            sr=sr(zz[2:].ravel()),
                            recent=sr(zz[-3:].ravel()),
                            final=sr(zz[-1]),
                            wins=int((np.prod(1 + zz[2:], axis=1) > 1).sum()),
                        )
                    )

        save("reference", 0, {"bot": ps[RULE]})
        for h in [14, 17, 19]:
            data = features(b, n, f, h)
            true = y.both.values - y.neither.values
            save("oracle_diagnostic", h, trading(b, ps, true, h))
            for label, x in list(data.items()) + [("forest", data["both"])]:
                pred, prior = fit(x, y.values, label == "forest")
                for j, event in enumerate(y):
                    for era, start in [("all", 376), ("recent", 1056)]:
                        a = y[event].values[start:]
                        v = pred[start:, j]
                        base = prior[start:, j]
                        auc = roc_auc_score(a, v)
                        skill = 1 - np.mean((a - v) ** 2) / np.mean((a - base) ** 2)
                        records.append(
                            dict(
                                tape=name,
                                hour=h,
                                model=label,
                                event=event,
                                era=era,
                                n=len(a),
                                events=a.sum(),
                                auc=auc,
                                brier_skill=skill,
                            )
                        )
                delta = np.nan_to_num(pred - prior)
                for variant, score in [
                    ("inventory", delta[:, 2] - delta[:, 3]),
                    (
                        "combined",
                        delta[:, 2] - delta[:, 3] + 2 * delta[:, 4] + delta[:, 6] - delta[:, 7],
                    ),
                ]:
                    for cut in [0, 0.1]:
                        side = (np.sign(score) * (abs(score) > cut)).astype(int)
                        save(f"{label}.{variant}.{cut}", h, trading(b, ps, side, h))
                for j in range(376, len(y)):
                    details.append(
                        dict(
                            tape=name,
                            model=label,
                            hour=h,
                            day=f.index[j],
                            expected=pred[j, 2] - pred[j, 3],
                            actual=true[j],
                            before_bp=(
                                b.close.iat[12 * j - 1] / b.open.iat[12 * (j - 1) + h - 8] - 1
                            )
                            * 1e4,
                            after_bp=r.iat[j],
                        )
                    )
    metrics = pd.DataFrame(records)
    metrics.to_csv(OUT / "forecast.csv", index=False)
    trades = pd.DataFrame(profit)
    trades.to_csv(OUT / "preposition.csv", index=False)
    detail = pd.DataFrame(details)
    detail.to_csv(OUT / "predictions.csv", index=False)
    draw(metrics, trades, detail)


def draw(metrics, trades, detail):
    fig, ax = plt.subplots(3, 2, figsize=(12, 9), constrained_layout=True)
    for col, name in enumerate(["Practice", "Challenge 4"]):
        u = metrics[(metrics.tape == name) & (metrics.era == "all")].copy()
        u["test"] = u.model + " " + u.hour.astype(str)
        z = u.pivot(index="event", columns="test", values="auc")
        a = ax[0, col]
        a.imshow(z, aspect="auto", cmap="RdBu", vmin=0.4, vmax=0.6)
        a.set_xticks(range(len(z.columns)), z.columns, rotation=40, ha="right", fontsize=8)
        a.set_yticks(range(len(z)), z.index, fontsize=9)
        for i in range(len(z)):
            for j in range(len(z.columns)):
                a.text(
                    j,
                    i,
                    f"{z.iloc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(z.iloc[i, j] - 0.5) > 0.065 else "black",
                )
        a.set_title(name + "   •   forecast AUC, chance = 0.50")
        a = ax[1, col]
        t = detail[(detail.tape == name) & (detail.model == "both") & (detail.hour == 19)]
        vals = t.groupby("actual")[["before_bp", "after_bp"]].mean()
        for j, k in enumerate(vals):
            a.bar(
                np.arange(3) + 0.35 * (j - 0.5),
                vals[k],
                width=0.34,
                color=colors[2 + j],
                label=["Prior final hour", "Release day"][j],
            )
        a.set_xticks(range(3), ["Neither", "Only one", "Both"])
        a.axhline(0, c="black", lw=0.7)
        a.legend(fontsize=8)
        a.set_title("Realized inventory labels and average return (bp)")
        a = ax[2, col]
        for i, k in enumerate(["pre_only", "forecast_day", "replace_late", "hold_first"]):
            z = trades[
                (trades.tape == name)
                & (trades.strategy == k)
                & (trades.case == "base")
                & (trades.model != "oracle_diagnostic")
            ]
            v = z.sr.dropna().sort_values().values
            a.scatter(np.linspace(-0.22, 0.22, len(v)) + i, v, c=colors[i], s=10)
        ref = trades[
            (trades.tape == name) & (trades.strategy == "bot") & (trades.case == "base")
        ].sr.iat[0]
        a.axhline(ref, ls="--", c=colors[2], label="Unchanged bot")
        a.axhline(0, c="black", lw=0.7)
        a.legend(fontsize=8, loc="lower right")
        a.set_xticks(range(4), ["Early only", "Forecast day", "Replace late", "Hold through 08"])
        a.set_title("Hourly Sharpe across forecast variants, 7 rounds")
    fig.savefig(OUT / "forecast.png", dpi=109)


if __name__ == "__main__":
    report()
