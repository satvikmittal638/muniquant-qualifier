"""Offline regression tests for Challenge 3 pre-opening votes."""

import pandas as pd
import pytest

from challenges.challenge_03.bot.news import RULE, NewsPolicy

FIRST = "2026-12-18 08:00"


def event(category, sentiment, window="pre_open", bar=FIRST):
    return dict(category=category, sentiment=sentiment, window=window, tradable_from_bar=bar)


def model(initial):
    bars = pd.DataFrame(
        {"open": 100.0, "close": 100.0},
        index=pd.date_range(end="2026-12-17 19:00", periods=120, freq="h"),
    )
    return NewsPolicy(bars, FIRST, initial)


def tick(policy, i, batch=()):
    return policy.on_bar(dict(step=i, mid=100, news=batch))


def test_rare_is_binary_and_resets_even_after_recovery():
    rare = event("PRODUCTION", "negative")
    p = model([rare, rare])
    assert tick(p, 0)[RULE] == 1
    assert tick(p, 0) is None
    for i in range(1, 11):
        assert tick(p, i, [rare])[RULE] == 1
    m = event("MACRO", "negative", bar="2026-12-21 08:00")
    assert p.on_bar(dict(step=11, mid=100, news=[m], recovered=True))[RULE] == 0
    assert tick(p, 12)[RULE] == -1


def test_pre_open_macro_net_and_after_close_exclusion():
    p = model(
        [
            event("MACRO", "positive"),
            event("MACRO", "negative"),
            event("MACRO", "positive", "after_close"),
            event("PRODUCTION", "negative", "after_close"),
        ]
    )
    assert tick(p, 0)[RULE] == 0
    p = model([event("MACRO", "negative"), event("PRODUCTION", "negative")])
    assert tick(p, 0)[RULE] == 0


@pytest.mark.parametrize("side,amount", [("positive", 2), ("negative", -2)])
def test_two_lot_limit(side, amount):
    p = model([event("MACRO", side), event("TRADE_POLICY", side)])
    for i in range(11):
        pred = tick(p, i)
        assert pred[RULE] == amount
        assert abs(pred["staged"]) == (1 if i < 5 else 2)


def test_wrong_clock_fails_closed():
    with pytest.raises(ValueError, match="clock"):
        model([event("PRODUCTION", "negative", bar="2026-12-21 08:00")])
