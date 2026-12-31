"""Clock, eligibility, risk and causality regression cases for Challenge 4."""

import time

import pytest

from challenges.challenge_04.bot.my_bot import FIRST, run, seed, validate
from challenges.challenge_04.bot.policy import Policy, opening
from harness.clock import next_bar


def item(sent="negative", cat="INVENTORIES", window="pre_open", bar=FIRST):
    return dict(category=cat, sentiment=sent, window=window, tradable_from_bar=bar)


def test_story():
    inv = item()
    correction = item("positive", window="after_close")
    demand = item("positive", cat="PHYSICAL_DEMAND")
    assert opening([], False) == 0
    assert opening([inv, inv], False) == 1
    assert opening([inv, correction], False) == 2
    assert opening([inv, correction], True) == 0
    assert opening([inv, demand], False) == 0
    assert opening([demand], False) == -2
    assert opening([correction], False) == 0
    assert opening([inv, correction, item(cat="PHYSICAL_DEMAND")], False) == 2
    assert opening([inv, demand, item(cat="PHYSICAL_DEMAND")], False) == 1


def test_overnight():
    p = Policy(FIRST, [item()], False)
    for i in range(24):
        bar = next_bar(p.bar)
        news = []
        if i == 5:
            news = [item("positive", window="intraday", bar=bar)]
        if i % 12 == 11:
            news = [item(bar=bar)]
        tick = dict(step=i, news=news, recovered=i == 5)
        assert p.tick(tick) == (0 if 11 <= i < 23 else 1)
        assert p.tick(tick) is None


def test_bad_clock():
    with pytest.raises(ValueError):
        Policy(FIRST, [item(bar=next_bar(FIRST))], False)
    for msg in [
        dict(step=0),
        dict(step=1, news=[]),
        dict(step=0, news=[], qualifier={"bar": "wrong"}),
    ]:
        with pytest.raises(ValueError):
            Policy(FIRST, [item()], False).tick(msg)


def test_fresh_start():
    validate()
    batch, warn = seed()
    assert len(batch) == 4 and not warn and all(e["tradable_from_bar"] == FIRST for e in batch)


@pytest.mark.parametrize(
    "reason", ["stale", "unauthenticated", "recovered", "pause", "late_account"]
)
def test_no_submit_on_bad_feed(reason, tmp_path):
    class Fake:
        feed_account = None if reason == "unauthenticated" else "demo"

        def stream(self, **kwargs):
            yield dict(type="snapshot", step=-1, state="ready", round="test", news=[item()])
            self.msg = dict(
                type="tick",
                step=0,
                round="test",
                ts=time.time() - (1 if reason == "stale" else 0),
                state="running",
                mid=3000,
                news=[],
                recovered=reason == "recovered",
                qualifier=dict(bar=FIRST, next_bar=next_bar(FIRST)),
            )
            yield self.msg

        def account(self):
            assert reason == "late_account"
            self.msg["ts"] -= 1
            return dict(position=0, bot=dict(position=0))

        def order(self, *args, **kwargs):
            raise AssertionError("Order on bad feed")

    if reason == "pause":
        (tmp_path / "PAUSE").touch()
    with pytest.raises(RuntimeError, match="Incomplete session"):
        run(Fake(), FIRST, [], False, dict(position=0), True, lambda e: None, controls=tmp_path)
