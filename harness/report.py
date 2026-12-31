"""No runtime fetches. Plotly, chart inputs and the evidence tables are embedded."""

import json
import time

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

from .common import PACKAGE, clean, read, write
from .strategies import RULES


def report(folder):
    start = time.monotonic()

    def artifact(name):
        file = folder / (name + ".json")
        return read(file) if file.exists() else {}

    payload = {
        k: artifact(k)
        for k in (
            "manifest",
            "plan",
            "audit",
            "scan",
            "ranking",
            "verification",
            "inference",
            "mock_faults",
            "mock_clean",
            "selftest",
        )
    }
    payload["titles"] = {k: v[2] for k, v in RULES.items()}
    stress = pd.read_csv(folder / "stress.csv")
    payload["blocks"] = stress.loc[
        stress.replicate == 0,
        [
            "fold",
            "rule",
            "scenario",
            "sharpe",
            "trades",
            "fees",
            "return_pct",
            "drawdown_pct",
            "shift",
        ],
    ].to_dict("records")
    payload["tables"] = {
        name: (folder / (name + ".csv")).read_text()
        for name in (
            "hypotheses",
            "event_controls",
            "strategy_comparisons",
            "decisions",
            "fills",
            "equity",
            "folds",
            "stress",
            "market_features",
            "development_returns",
            "portfolio",
        )
        if (folder / (name + ".csv")).is_file()
    }
    eq = pd.read_csv(folder / "equity.csv")
    decisions = pd.read_csv(folder / "decisions.csv")
    payload["equity"] = dict(
        account=eq.equity.tolist(),
        price=eq.mid.tolist(),
        initial=decisions.open.iloc[0],
        position=decisions.held.tolist(),
        drawdown=(
            100 * (eq.equity / np.maximum.accumulate(np.r_[1e6, eq.equity])[1:] - 1)
        ).tolist(),
    )
    template = (PACKAGE / "report.html").read_text()
    data = json.dumps(clean(payload), allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    html = template.replace("/*PLOTLY*/", get_plotlyjs()).replace("/*PAYLOAD*/", data)
    write(folder / "report.html", html)
    return round(time.monotonic() - start, 3)
