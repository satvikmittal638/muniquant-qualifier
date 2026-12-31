"""Update every 34 game days using only previously completed data."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from ..extensions.paths import fast, inputs, metrics
from ..extensions.priority import NAME
from ..extensions.search import candidates, context
from .cross import OFFSET, OUT, dictionary


def forecasts(x):
    base, gate, _ = dictionary(x)
    states = np.column_stack([v[OFFSET:] for v in gate.values()]).astype(float)
    atoms = np.column_stack([v[OFFSET:] for v in base.values()]).astype(float)
    t = x.w.iloc[OFFSET:].to_numpy() / 1000
    env = x.day.iloc[OFFSET:]
    a = np.column_stack([atoms, states, t, env.score, x.vol[OFFSET:] / 50])
    daily = x.b.close.to_numpy().reshape(-1, 12)[OFFSET:]
    start = x.price[OFFSET * 12 :: 12]
    saved = []
    for lo in range(170, 510, 34):
        tr = a[:lo]
        z = (a[: lo + 34] - tr.mean(0)) / np.maximum(0.35, tr.std(0))
        _, cols = np.unique(z[:lo].T, axis=0, return_index=True)
        z = z[:, cols]
        kernel = z @ z[:lo].T / z.shape[1]
        responses = 1e4 * (daily[:, [0, 2, 11]] / start[:, None] - 1)
        y = responses[:lo]
        center = y.mean(0)
        sd = y.std(0)
        y = np.clip((y - center) / sd, -2.5, 2.5)
        allpred = {}
        for k, gram in [
            ("linear", kernel),
            ("pair", kernel + kernel**2),
            ("cubic", kernel + kernel**2 + kernel**3),
        ]:
            coef = np.linalg.solve(gram[:lo] + 2 * np.eye(lo), y)
            pred = gram[lo:] @ coef
            allpred[k] = pred
        forest = ExtraTreesRegressor(
            n_estimators=160,
            max_depth=5,
            min_samples_leaf=15,
            random_state=5,
            n_jobs=1,
            max_features=0.5,
        )
        forest.fit(z[:lo], y)
        allpred["trees"] = forest.predict(z[lo:])
        allpred["mixed"] = np.mean(list(allpred.values()), 0)
        for name, p in allpred.items():
            for j, h in enumerate((1, 3, 12)):
                for d, v in enumerate(p[:, j]):
                    saved.append(dict(model=name, h=h, day=env.index[lo + d], vote=v))
    votes = pd.read_csv(OUT / "cross_votes.csv", parse_dates=["day"])
    votes["model"] = "rank" + votes.k.astype(str)
    return pd.concat([pd.DataFrame(saved), votes.drop(columns="k")], ignore_index=True)


def assess(x, df):
    ctx = context(x)
    records = []
    for j in [1226, 1396]:
        lo = j * 12
        q = candidates(ctx, lo, lo + 2040)[NAME]
        baseline = metrics(*fast(x, lo, q))
        for (model, h), data in df.groupby(["model", "h"]):
            v = data.set_index("day").vote.reindex(x.day.index[j : j + 170]).to_numpy()
            assert np.isfinite(v).all()
            for level in ("any", "selective"):
                cut = 0 if level == "any" else (0.4 if model.startswith("rank") else 0.15)
                sign = np.sign(v) * (abs(v) > cut)
                pos = np.where(np.arange(12)[None, :] < h, sign[:, None], 0).astype(int).ravel()
                pos[0] = 0
                for method, p in [
                    ("standalone", pos),
                    ("flat_only", np.where(q == 0, pos, q)),
                    ("veto", np.where((q * pos < 0) & (abs(q) == 1), 0, q)),
                ]:
                    row = metrics(*fast(x, lo, p))
                    records.append(
                        dict(
                            model=model,
                            level=level,
                            h=h,
                            day=j,
                            method=method,
                            delta=row["sharpe"] - baseline["sharpe"],
                            lift=row["net"] - baseline["net"],
                            changes=np.sum(q != p),
                            lag=metrics(*fast(x, lo, p, 2.5, 1))["sharpe"],
                            fees_sr=metrics(*fast(x, lo, p, 5))["sharpe"],
                            **row,
                        )
                    )
    result = pd.DataFrame(records)
    result.to_csv(OUT / "ensemble.csv", index=False)
    summary = (
        result.groupby(["method", "model", "h", "level"])
        .agg(
            worst=("sharpe", "min"),
            min_lift=("delta", "min"),
            avg=("sharpe", "mean"),
            min_trades=("trades", "min"),
            sum_net=("net", "sum"),
            min_changes=("changes", "min"),
            min_lag=("lag", "min"),
            min_double=("fees_sr", "min"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "ensemble_summary.csv", index=False)
    for method in ("standalone", "flat_only", "veto"):
        s = summary[(summary.method == method) & (summary.min_trades >= 8)].sort_values(
            "min_lift" if method != "standalone" else "worst", ascending=False
        )
        print(s.head(5).round(3).to_string(index=False))
        print(
            "both positive gross or incremental count",
            sum((s.worst if method == "standalone" else s.min_lift) > 0),
            len(s),
        )


def main():
    x = inputs()
    rows = forecasts(x)
    rows.to_csv(OUT / "forecasts.csv", index=False)
    assess(x, rows)


if __name__ == "__main__":
    main()
