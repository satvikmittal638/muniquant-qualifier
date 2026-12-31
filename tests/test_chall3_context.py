"""Readiness, opening batch, timing and volatility checks without network access."""

from unittest.mock import Mock

import pandas as pd
import pytest

from challenges.challenge_03.bot import live
from challenges.challenge_03.bot.context import RULE, ContextPolicy, opening_vote

FIRST = "2026-12-18 08:00"


def item(category, window, strength=0.4, sentiment="positive"):
    return dict(
        category=category,
        window=window,
        tradable_from_bar=FIRST,
        sentiment=sentiment,
        strength=strength,
    )


geo = item("GEOPOLITICS", "pre_open")
pro = item("PRODUCTION", "after_close")
other = item("MACRO", "after_close")


def test_opening_composition():
    assert opening_vote([geo, geo]) == 0
    assert opening_vote([geo, geo, other]) == 1
    assert opening_vote([geo, geo, pro]) == 0
    assert opening_vote([geo, pro]) == 0
    assert opening_vote([geo, pro, item("PRODUCTION", "after_close", 0.1)]) == -1
    assert opening_vote([geo, geo, item("PRODUCTION", "after_close", 0.6, "negative")]) == 1
    assert opening_vote([item("PRODUCTION", "after_close", 0.6)]) == 0


@pytest.mark.parametrize("move,limit", [(0.002, 2), (0.008, 1)])
def test_cap_set_once_per_day(move, limit):
    b = pd.DataFrame(
        dict(open=[100.0] * 120, close=[100 * (1 + move), 100 * (1 - move)] * 60),
        index=pd.date_range(end="2026-12-17 19:00", periods=120, freq="h"),
    )
    p = ContextPolicy(b, FIRST, [geo, geo, other, item("TRADE_POLICY", "pre_open")])
    for step in range(11):
        assert p.on_bar(dict(step=step, mid=100, news=[]))[RULE] == limit
    assert p.on_bar(dict(step=11, mid=100, news=[]))[RULE] == 0
    assert p.context == 0


def test_existing_identity_never_registers(monkeypatch):
    master = Mock()
    monkeypatch.setattr(live, "retrieve", lambda name: "dummy")
    bots = [dict(name=live.NAME, active=True)]
    assert live.named_key(master, bots, False) == "dummy"
    for bad in ([], [dict(name=live.NAME, active=False)], [dict(name="v1", active=True)]):
        with pytest.raises(ValueError):
            live.named_key(master, bad, False)
    with pytest.raises(ValueError):
        live.named_key(master, bots, True)
    master.request.assert_not_called()
