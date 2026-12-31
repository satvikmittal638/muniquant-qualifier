"""Offline diagnostics. Archived forecasts are comparison inputs only."""

import numpy as np
import pandas as pd

from harness.common import BARS, ROOT
from harness.metrics import sharpe
from harness.sim import matrix_eval

from .research import OUT, candidates, frame, hold, source

ARCHIVE = ROOT / "challenges/challenge_03/research" / "artifacts"
STARTS = np.arange(4512, 18792, BARS)


def screen(h, plans):
    q = np.stack(list(plans.values()))
    data = []
    for fee, delay in [(2.5, 0), (5, 1)]:
        ret = []
        for start in STARTS:
            part = h.bars.iloc[start : start + BARS]
            targets = q[:, start : start + BARS].copy()
            targets[:, 0] = 0
            if delay:
                targets[:, 1:] = targets[:, :-1].copy()
            paths = matrix_eval(part.open.to_numpy(), part.close.to_numpy(), targets, fee)
            ret.append([x.returns for x in paths])
        for name, rs in zip(plans, np.array(ret).transpose(1, 0, 2), strict=True):
            ss = np.array([sharpe(x) for x in rs])
            data.append(
                dict(
                    rule=name,
                    case="stress" if delay else "base",
                    dev=sharpe(rs[:-1].ravel()),
                    positive=(ss[:-1] > 0).sum(),
                    last=ss[-1],
                    all_sr=sharpe(rs.ravel()),
                    **{f"fold{k + 2}": s for k, s in enumerate(ss)},
                )
            )
    return pd.DataFrame(data)


def archived():
    with (
        np.load(ARCHIVE / "chall3_compact_preds.npz") as a,
        np.load(ARCHIVE / "chall3_preds.npz") as b,
    ):
        np.testing.assert_array_equal(a["starts"], STARTS)
        keys = [
            "MLP16_C3_FULL_COMPACT_LIVE_H12",
            "MLP16_C3_MR_MOM_ENT_VOL_H12",
            "RD_C3_FULL_COMPACT_LIVE_H12",
            "R_C3_MR_MOM_ENT_VOL_H24",
            "ENS_UNSEL_MH_ALL",
            "Ridge1e3__ONLY_VOL_LIVE__H12",
        ]
        for key in keys:
            p = pd.Series(a[key] if key in a else b[key])
            for name, window in [
                ("z", p.shift().rolling(1440, min_periods=240)),
                ("scale", p.shift().expanding(min_periods=240)),
            ]:
                scores = (
                    (p - (window.mean() if name == "z" else 0)) / window.std().replace(0, np.nan)
                ).fillna(0)
                for th in [1.0, 1.5]:
                    q = np.zeros(18792, int)
                    for start in STARTS:
                        pos = 0
                        for i in range(start + 1, start + BARS):
                            v = scores.iat[i - STARTS[0]]
                            if abs(v) > th:
                                pos = int(np.sign(v))
                            elif v * pos < 0.3 * th:
                                pos = 0
                            q[i] = pos
                    yield f"{key}_{name}{th}", q


def headlines(h):
    d = h.news.copy()
    d["sign"] = d.sentiment.map({"positive": 1, "negative": -1})

    def signal(category, window):
        v = d[(d.category == category) & (d.window == window)]
        return v.groupby("tradable_from_bar").sign.sum().reindex(h.bars.index, fill_value=0)

    for cat, window, side, hours in [
        ("PHYSICAL_DEMAND", "intraday", 1, 3),
        ("PHYSICAL_DEMAND", "intraday", 1, 6),
        ("INVENTORIES", "pre_open", -1, 6),
        ("PRODUCTION", "after_close", -1, 12),
        ("MACRO", "pre_open", 1, 12),
        ("TRADE_POLICY", "pre_open", 1, 12),
    ]:
        x = signal(cat, window)
        yield (
            f"{cat}_{hours}",
            np.sign(x.rolling(hours, min_periods=1).sum().to_numpy()).astype(int) * side,
        )
    rare = d[(d.category == "PRODUCTION") & (d.window == "pre_open") & (d.sign < 0)]
    yield "rare_production", hold(h.bars.index[::12].isin(rare.tradable_from_bar), 0)


def mix(base, extras):
    plans = {"staged": base}
    for name, q in extras:
        plans[name] = q
        plans["add_" + name] = np.clip(base + q, -2, 2)
        plans["idle_" + name] = np.where(base == 0, q, base)
    return plans


if __name__ == "__main__":
    h = source(True)
    base = candidates(h, frame(h))["staged"]
    df = screen(h, mix(base, [*headlines(h), *archived()]))
    df.to_csv(OUT / "screen.csv", index=False)
    print(
        df.pivot(index="rule", columns="case", values=["dev", "positive", "last", "all_sr"])
        .sort_values(("dev", "base"), ascending=False)
        .head(16)
        .round(2)
        .to_string()
    )
