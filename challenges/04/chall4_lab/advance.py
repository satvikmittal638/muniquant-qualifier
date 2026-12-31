"""Probe the isolated 14:00 result for sensitivity, trade count and transfer."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .forecast import features, labels, trading
from .links import links
from .policy import RULE
from .search import paths, sr
from .tapes import OUT, books


def main():
    data = books()
    training = {
        name: (features(b, n, f, 14)["news"], labels(f), f.index)
        for name, (b, n, f, _) in data.items()
    }
    rows = []
    for name, args in data.items():
        b, _n, _f, _r = args
        ps = links(*args)
        x, y, days = training[name]
        for source, (xx, yy, dates) in training.items():
            for strength in [0.0005, 0.001, 0.002]:
                score = np.zeros(len(x))
                for i in range(376, len(x), 170):
                    ok = (np.arange(len(xx)) >= 51) & (dates < days[i])
                    scale = StandardScaler().fit(xx[ok])
                    for k, sign in [("both", 1), ("neither", -1)]:
                        model = LogisticRegression(C=strength, max_iter=500).fit(
                            scale.transform(xx[ok]), yy[k][ok]
                        )
                        pred = model.predict_proba(scale.transform(x[i : i + 170]))[:, 1]
                        score[i : i + 170] += sign * (pred - yy[k][ok].mean())
                for cut in [0.06, 0.08, 0.09, 0.10, 0.11, 0.12]:
                    side = (np.sign(score) * (abs(score) > cut)).astype(int)
                    q = trading(b, ps, side, 14)
                    active = q["pre_only"][376 * 12 :].reshape(7, 170, 12)[:, :, 6]
                    prior = active.ravel() != 0
                    sign = active.ravel()[prior]
                    targets = (y.both - y.neither).values
                    matches = np.roll(targets, -1)[376:][prior]
                    actual = b.close.values[11::12] / b.open.values[6::12] - 1
                    z = paths(b, np.stack([q["pre_only"], q["hold_first"], ps[RULE]]))[:, 2:]
                    eq = np.cumprod(1 + z, axis=2) * 1e6
                    pnl = np.diff(eq[0], axis=1, prepend=1e6).reshape(-1, 12).sum(1)
                    rows.append(
                        dict(
                            tape=name,
                            source=source,
                            C=strength,
                            cut=cut,
                            trades=len(sign),
                            minimum=(active != 0).sum(axis=1).min(),
                            eligible_rounds=((active != 0).sum(axis=1) >= 8).sum(),
                            before_bp=np.mean(sign * actual[376:][prior]) * 1e4
                            if len(sign)
                            else None,
                            correct=(matches == sign).sum(),
                            opposite=(matches == -sign).sum(),
                            pre_sr=sr(z[0].ravel()),
                            net=pnl.sum(),
                            without5=np.sort(pnl)[:-5].sum(),
                            hold_gain=sr(z[1].ravel()) - sr(z[2].ravel()),
                            recent_gain=sr(z[1, -3:].ravel()) - sr(z[2, -3:].ravel()),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "advance.csv", index=False)
    print(table[(table.C == 0.001) & (table.cut == 0.1)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
