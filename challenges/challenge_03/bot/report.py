"""Private self-contained view of the frozen tests. Never connects to the venue."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

from harness.common import clean, read, write

from .research import BLOCK, OUT, START, frame, source


def placebo(days, bars):
    """Permute signed events among the same weekdays within each block.

    The afternoon add and evening exit are always charged, even on the final day
    in this diagnostic. The exact replay in the main tables settles at mid.
    """
    x = bars.open.to_numpy().reshape(-1, 12)[START:]
    c = bars.close.to_numpy().reshape(-1, 12)[START:, 11]
    signed = days.pair.to_numpy()[START:]
    moves = (2 * c - x[:, 1] - x[:, 6]) * 25
    fee = (2 * c + x[:, 1] + x[:, 6]) * 25 * 0.00025
    rng = np.random.default_rng(9947)
    results = {}
    for label, sl in [("development", slice(0, -170)), ("test", slice(-170, None))]:
        s = signed[sl]
        actual = (s * moves[sl] - abs(s) * fee[sl]).sum()
        samples = np.zeros(10000)
        for start in range(0, len(s), BLOCK):
            for i in range(5):
                part = slice(start + i, start + BLOCK, 5)
                draws = rng.permuted(np.tile(s[part], (10000, 1)), axis=1)
                samples += (draws * moves[sl][part] - abs(draws) * fee[sl][part]).sum(axis=1)
        results[label] = dict(
            p=(1 + int(sum(samples >= actual))) / 10001,
            pnl=actual,
            bounds=np.quantile(samples, [0.025, 0.975]),
        )
    return results


def generate():
    h = source(True)
    days = frame(h)
    placebos = placebo(days, h.bars)
    write(OUT / "placebos.json", placebos)
    a = pd.read_csv(OUT / "development_folds.csv")
    b = pd.read_csv(OUT / "held_out.csv")
    s = pd.read_csv(OUT / "development_summary.csv")

    def records(df):
        return df[
            [
                "rule",
                "fold",
                "scenario",
                "pnl",
                "sharpe",
                "trades",
                "wins",
                "drawdown_pct",
                "without_best3",
            ]
        ].to_dict("records")

    kept = [
        "staged",
        "pair_14",
        "mix_revert_3_1.5_1",
        "weekday",
        "passive",
        "all_news",
        "m",
        "t",
        "single",
    ]
    series = {}
    for k in kept[:3]:
        data = pd.read_csv(OUT / f"{k}_replay.csv")
        series[k] = dict(pnl=data.equity.to_numpy() - 1e6, q=data.target.to_numpy())
    info = dict(
        rows=records(pd.concat([a[a.rule.isin(kept)], b])),
        symbols=kept,
        series=series,
        days=days.index[-170:].strftime("%Y-%m-%d").tolist(),
        perm=placebos,
        sel=read(OUT / "selection.json"),
        diag=read(OUT / "diagnostics.json"),
        trials=s[s.scenario == "base"].sort_values("sr", ascending=False).to_dict("records"),
    )
    html = (
        Path(__file__).with_name("template.html").read_text().replace("/*VENDOR*/", get_plotlyjs())
    )
    payload = json.dumps(clean(info), allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    write(OUT / "report.html", html.replace("/*DATA*/", payload))
    print(placebos)


if __name__ == "__main__":
    generate()
