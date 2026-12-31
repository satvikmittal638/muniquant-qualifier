"""Run offline only. The original mock check makes no connections to the game."""

import json
from unittest.mock import patch

import numpy as np

from challenges.challenge_04.bot.rehearse import check
from challenges.challenge_04.bot.research import BLOCK, candidates, features
from challenges.challenge_04.bot.verify import inputs
from harness.common import write
from harness.sim import PaperExchange

from . import live
from .links import links
from .policy import RULE, Policy
from .search import paths
from .tapes import OUT, books


def parity(b, n, start, plan):
    first, batch, warn, ticks = inputs(b, n, start)
    json.dumps([batch, ticks])
    state = Policy(first, batch, warn)
    assert state.target == plan[start]
    positions = [0]
    for msg in ticks:
        value = state.tick(msg)
        if value is not None:
            positions.append(value)
    np.testing.assert_array_equal(positions[1:], plan[start + 1 : start + BLOCK])
    return np.array(positions)


def run():
    report = {}
    for name, (b, n, f, r) in books().items():
        pl = links(b, n, f, r)
        np.testing.assert_array_equal(pl["v1"], candidates(features(b, n))["inventory_chain"])
        q = pl[RULE]
        verified = 0
        for i, start in enumerate(range(432, len(b), BLOCK)):
            positions = parity(b, n, start, q)
            for fee, delay in [(2.5, 0), (5, 1)]:
                actual = positions if not delay else np.r_[0, positions[:-1]]
                bars = b.iloc[start : start + BLOCK]
                sim = PaperExchange(fee=fee).run(bars.open.values, bars.close.values, actual)
                assert sim.rejected == 0 and sim.trades >= 8
                np.testing.assert_allclose(sim.returns, paths(b, q, fee, delay)[0, i], atol=1e-13)
            verified += len(positions)
        report[name] = dict(targets=verified)
        if name == "Challenge 4":
            # Scope the substitution to the in-process socket-pair test.
            with patch("challenges.challenge_04.bot.rehearse.run", live.run):
                for label, fault, enabled in [
                    ("clean", False, True),
                    ("fault", True, True),
                    ("observer", False, False),
                ]:
                    report[name][label] = check(b, n, positions, fault, enabled)
    write(live.PROOF, dict(version=live.version(), rule=RULE, checks=report))
    print(report)
    (OUT / "replay.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
