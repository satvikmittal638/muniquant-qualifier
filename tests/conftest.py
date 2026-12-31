"""Skip only integration tests whose private local inputs are missing."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "practice_chall" / "muniquant_qualifier_history"
C4 = HISTORY.with_name(HISTORY.name + " 4")
PROOFS = ROOT / "chall4_bot" / "results"


def history(folder):
    return [folder / name for name in ("prices_hourly.csv", "news.csv")]


REQUIRED = {
    "test_core.py::test_market_identity": history(HISTORY),
    "test_core.py::test_challenge_isolation_and_stale_rejection": history(HISTORY),
    "test_core.py::test_missing_or_duplicate_bar": history(HISTORY),
    "test_core.py::test_synthetic_discovery_and_null_fdr": history(HISTORY),
    "test_chall4_lab.py::test_causal": history(HISTORY) + history(C4),
    "test_chall4_lab.py::test_advance_cutoff": history(HISTORY) + history(C4),
    "test_chall4.py::test_fresh_start": history(C4)
    + [PROOFS / "decision.json", PROOFS / "holdout.json"],
}


def pytest_collection_modifyitems(items):
    for item in items:
        needs = REQUIRED.get(f"{item.path.name}::{item.name}", ())
        missing = [str(p.relative_to(ROOT)) for p in needs if not p.is_file()]
        if missing:
            item.add_marker(pytest.mark.skip(reason="Local inputs required " + ", ".join(missing)))
