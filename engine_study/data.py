"""Offline historical and observed session inputs. Days refer to the first eligible bar."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from challenges.challenge_04.lab.tapes import view

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "engine_study/results"
SESSIONS = {
    "C3": "challenges/challenge_03/bot/sessions/20261224T175115Z",
    "C4": "challenges/challenge_04/lab/sessions/20261225T070052.849724Z",
}


def load():
    market = {}
    for number, key in enumerate(("Practice", "C2", "C3", "C4"), start=1):
        path = ROOT / "challenges" / f"challenge_{number:02d}"
        b, n, f, _ = view(path)
        assert len(f) * 12 == len(b) and (b.open.values[1:] == b.close.values[:-1]).all()
        market[key] = [(b, n, f)]
        if key not in SESSIONS:
            continue
        rows = [
            json.loads(s) for s in (ROOT / SESSIONS[key] / "events.jsonl").read_text().splitlines()
        ]
        ticks = [r["message"] for r in rows if r["kind"] == "tick"]
        assert [r["step"] for r in ticks] == list(range(2040))
        dates = pd.to_datetime([r["qualifier"]["bar"] for r in ticks])
        assert dates[0].normalize() == b.index[-1].normalize() + pd.offsets.BDay(1)
        mid = np.array([r["mid"] for r in ticks])
        live = pd.DataFrame({"open": np.r_[b.close.iat[-1], mid[:-1]], "close": mid}, index=dates)
        first = next(r["news"] for r in rows if r["kind"] in ("ready", "initial"))
        for j, batch in enumerate([first] + [r["news"] for r in ticks]):
            assert all(pd.Timestamp(e["tradable_from_bar"]) == dates[j] for e in batch)
        news = pd.DataFrame(first + [e for r in ticks for e in r["news"]])
        for field in ["timestamp", "tradable_from_bar"]:
            news[field] = pd.to_datetime(news[field])
        assert (news.timestamp < news.tradable_from_bar).all()
        assert not news.duplicated(
            ["timestamp", "category", "sentiment", "strength", "window"]
        ).any()
        counts = (
            news.groupby([news.tradable_from_bar.dt.normalize(), keys(news)])
            .size()
            .unstack(fill_value=0)
        )
        counts = counts.reindex(index=dates[::12].normalize(), columns=f.columns, fill_value=0)
        assert counts.values.sum() == len(news)
        market[key].append((live, news, counts))
    return market


def keys(news):
    return (
        news.category.str[:4]
        + "_"
        + news.window.str[:3]
        + np.where(news.sentiment == "positive", "+", "-")
    )


def returns(b):
    return np.log(b.close / b.open).to_numpy().reshape(-1, 12) * 10000
