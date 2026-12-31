"""Control timing and lookback behavior of the chosen challenge strategy."""

import pandas as pd
import pytest

from challenges.challenge_03.bot.adaptive import RULE, AdaptivePolicy, weekday_signal

FIRST = "2026-12-18 08:00"


def item(category="MACRO", side="positive", window="pre_open", bar=FIRST):
    return dict(
        category=category, window=window, sentiment=side, strength=0.5, tradable_from_bar=bar
    )


def make(events, volatility=0.001):
    b = pd.DataFrame(
        dict(
            open=100.0, close=[100 * (1 + volatility), 100 * (1 - volatility)] * 120, volume_lots=10
        ),
        index=pd.date_range(end="2026-12-17 19:00", periods=240, freq="h"),
    )
    return AdaptivePolicy(b, FIRST, events, [0] * 120)


def tick(p, step, vol=15, price=101, news=()):
    return p.on_bar(dict(step=step, volume=vol, mid=price, news=news))


def test_three_closed_observations_and_reset():
    p = make([item()])
    assert tick(p, 0)[RULE] == 1
    assert tick(p, 0) is None
    assert tick(p, 1)[RULE] == 1
    assert tick(p, 2)[RULE] == 2
    for i in range(3, 11):
        assert tick(p, i, price=98)[RULE] == 2
    assert tick(p, 11)[RULE] == 0
    assert not p.confirmed
    assert len(p.scores) == 120


@pytest.mark.parametrize(
    "vol,price,volatility", [(10, 101, 0.001), (None, 101, 0.001), (15, 99, 0.001), (15, 101, 0.01)]
)
def test_no_increase_with_missing_low_or_disagreeing_data(vol, price, volatility):
    p = make([item()], volatility)
    for i in range(3):
        assert tick(p, i, vol, price)[RULE] == 1
    assert not p.confirmed


def test_short_and_rare_news():
    p = make(
        [
            item("MACRO", "negative"),
            item("PRODUCTION", "negative"),
            item("GEOPOLITICS", "positive", "after_close"),
        ]
    )
    assert tick(p, 0, price=99)[RULE] == -1
    assert tick(p, 1, price=99)[RULE] == -1
    assert tick(p, 2, price=99)[RULE] == -2
    p = make([item("MACRO", "negative"), item("TRADE_POLICY", "positive")])
    assert tick(p, 0)[RULE] == 0
    p = make([item("GEOPOLITICS", "positive", "after_close")])
    assert tick(p, 0)[RULE] == 1


def test_calendar_and_clock():
    assert weekday_signal("2026-12-15 08:00", [item("PRODUCTION", "positive", "after_close")]) == -1
    assert weekday_signal("2026-12-16 08:00", [item("GEOPOLITICS", "negative")]) == 1
    p = make([])
    assert p.calendar == 0
    with pytest.raises(ValueError):
        tick(p, 1)
