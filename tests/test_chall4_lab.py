from itertools import product

import numpy as np
import pytest

from challenges.challenge_04.lab.links import links
from challenges.challenge_04.lab.policy import RULE, Policy, opening
from challenges.challenge_04.lab.replay import parity
from challenges.challenge_04.lab.tapes import books


def item(cat, positive=True, window="pre_open", when="2026-12-21 08:00"):
    return dict(
        category=cat,
        window=window,
        sentiment="positive" if positive else "negative",
        tradable_from_bar=when,
    )


def test_opening():
    pos = item("INVENTORIES")
    neg = item("INVENTORIES", False)
    evening = item("INVENTORIES", True, "after_close")
    assert opening([], True) == 0
    assert opening([item("MACRO")], False) == -1
    assert opening([pos, pos], False) == 0
    assert opening([pos, neg], False) == 1
    assert opening([pos, neg], True) == 0
    assert opening([pos, neg, evening, evening], False) == 2
    assert opening([evening], True) == 0
    for g, t in product([False, True], repeat=2):
        assert opening([pos, item("GEOPOLITICS", g), item("TRADE_POLICY", t)], False) == (
            1 if t == g else -1
        )
    assert opening([pos, item("ENERGY_COSTS"), item("GEOPOLITICS")], False) == 0
    assert (
        opening([pos, item("ENERGY_COSTS"), item("GEOPOLITICS", False, "after_close")], False) == -1
    )
    assert opening([pos, item("ENERGY_COSTS"), item("TRADE_POLICY", False)], False) == -1


def test_clock():
    state = Policy("2026-12-21 08:00", [], False)
    msg = dict(step=0, news=[item("INVENTORIES", True, "intraday", "2026-12-21 09:00")])
    assert state.tick(msg) == 0 and state.warning
    assert state.tick(msg) is None
    with pytest.raises(ValueError, match="Gap"):
        state.tick(dict(step=2, news=[]))
    with pytest.raises(ValueError, match="mistimed"):
        state.tick(dict(step=1, news=[item("INVENTORIES")]))


def test_causal():
    for b, n, f, r in books().values():
        a = links(b, n, f, r)[RULE]
        z = f.copy()
        z.loc[z.index[-1], z.columns.str.contains("int")] = 100
        np.testing.assert_array_equal(a, links(b, n, z, -r)[RULE])
        np.testing.assert_array_equal(
            a[:-2040], links(b.iloc[:-2040], n, f.iloc[:-170], r.iloc[:-170])[RULE]
        )
        parity(b, n, len(b) - 2040, a)


def test_energy_pair_has_one_vote():
    # Combined threat can only add one to the -1 inventory signal plus +1 policy agreement.
    events = [item("ENERGY_COSTS"), item("TRADE_POLICY"), item("GEOPOLITICS", True, "after_close")]
    assert opening(events, False) == 1


def test_advance_cutoff():
    from challenges.challenge_04.lab.forecast import features, trading

    b, n, f, _ = books()["Challenge 4"]
    i = 1199
    for h in [14, 17, 19]:
        x = features(b, n, f, h)["both"]
        cutoff = b.index[(i - 1) * 12 + h - 8]
        price = b.copy()
        price.loc[cutoff:, ["close", "volume_lots"]] = 1
        price.loc[price.index > cutoff, "open"] = 1
        short = features(price, n[n.tradable_from_bar <= cutoff], f, h)["both"]
        np.testing.assert_allclose(x[: i + 1], short[: i + 1])
        side = np.zeros(len(f))
        side[i] = 1
        q = trading(b, {RULE: np.zeros(len(b))}, side, h)["pre_only"]
        np.testing.assert_array_equal(np.flatnonzero(q), np.arange((i - 1) * 12 + h - 8, i * 12))
