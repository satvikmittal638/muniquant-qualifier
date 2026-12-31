"""Paths use starting equity followed by one mark per bar. Positions are lots held during each bar."""

from dataclasses import dataclass, field

import numpy as np

from .common import MARKET
from .execution import Pacer, clip_order, limited_target

SCENARIOS = {
    "base": (2.5, 0),
    "double_fee": (5.0, 0),
    "lag_1h": (2.5, 1),
    "stress": (5.0, 1),
    "outage": (2.5, 0),
}


@dataclass
class PathResult:
    equity: np.ndarray
    positions: np.ndarray
    trades: int
    fees: float
    turnover: int
    fill_count: int
    rejected: int = 0
    backend: str = "paper"
    fallback: str = ""
    fills: list = field(default_factory=list)

    @property
    def returns(self):
        return self.equity[1:] / self.equity[:-1] - 1


class PaperExchange:
    def __init__(self, fee=2.5, rules=MARKET):
        self.rules = rules
        self.fee = fee
        self.cash = self.fees = 0.0
        self.position = self.trades = self.turnover = self.rejected = 0
        self.entered = None
        self.pacer = Pacer(rules)
        self.fills = []
        self.marks = [float(rules["capital"])]
        self.held = []

    def equity(self, price):
        return self.rules["capital"] + self.cash + self.position * price * self.rules["lot"]

    def fill(self, i, qty, mid, settlement=False, price=None):
        if qty == 0:
            return
        before = self.position
        if price is None:
            slip = 0 if settlement else self.fee * (1 if qty > 0 else -1) / 10000
            price = mid * (1 + slip)
        self.position += qty
        self.cash -= qty * price * self.rules["lot"]
        cost = qty * (price - mid) * self.rules["lot"]
        self.fees += cost
        self.turnover += abs(qty)
        if before * self.position <= 0:
            if before and i > self.entered:
                self.trades += 1
            self.entered = i if self.position else None
        self.fills.append(
            dict(
                bar=i,
                qty=qty,
                price=price,
                position=self.position,
                cost=cost,
                settlement=settlement,
                completed=self.trades,
            )
        )

    def submit(self, i, target, mid, fault=None):
        while self.position != target:
            if not self.pacer.allow(i * self.rules["seconds"]):
                break
            qty = clip_order(self.position, target, self.rules)
            allowed = limited_target(
                self.position, self.position + qty, self.equity(mid), mid, self.rules
            )
            if allowed != self.position + qty or fault in (422, 429):
                self.rejected += 1
                break
            self.fill(i, qty, mid)

    def mark(self, close):
        self.held.append(self.position)
        self.marks.append(self.equity(close))

    def finish(self, close):
        self.fill(len(self.held), -self.position, close, settlement=True)
        self.marks[-1] = self.equity(close)
        return PathResult(
            np.array(self.marks),
            np.array(self.held),
            self.trades,
            self.fees,
            self.turnover,
            len(self.fills),
            self.rejected,
            fills=self.fills,
        )

    def run(self, opens, closes, targets, unavailable=(), faults=None):
        blocked = set(unavailable)
        faults = faults or {}
        for i, (price, close, desired) in enumerate(zip(opens, closes, targets, strict=True)):
            if i not in blocked:
                self.submit(i, int(desired), float(price), faults.get(i))
            self.mark(float(close))
        return self.finish(float(closes[-1]))


def outage(n, seed):
    rng = np.random.default_rng(seed)
    lost = rng.random(n) < 0.10
    start = int(rng.integers(max(1, n - 23)))
    lost[start : start + 24] = True
    return np.flatnonzero(lost)


def matrix_eval(opens, closes, targets, fee=2.5, *, unavailable=(), dynamic=False, rules=MARKET):
    """Batch static paths. Escalate a whole row if a single constraint may bind."""
    q = np.atleast_2d(targets)
    if not np.isfinite(q).all() or (q != np.trunc(q)).any():
        raise ValueError("Expect whole lot targets")
    q = q.astype(int)
    dq = np.diff(q, axis=1, prepend=0)
    volume = abs(dq)
    costs = volume * opens * rules["lot"] * fee / 10000
    cash = np.cumsum(-dq * opens * rules["lot"] - costs, axis=1)
    values = rules["capital"] + cash + q * closes * rules["lot"]
    capital = np.full((len(q), 1), rules["capital"])
    equity = np.hstack((capital, values))
    tight = (abs(q) + 1) * opens * rules["lot"] >= equity[:, :-1] * rules["gross_cap"]
    crossing = (q != 0) & (q * np.roll(q, -1, axis=1) <= 0)
    crossing[:, -1] = q[:, -1] != 0
    results = []
    for j, row in enumerate(q):
        reason = ""
        if len(unavailable) or dynamic:
            reason = "faults or dynamic sizing"
        elif tight[j].any() or abs(row).max() >= rules["position_limit"] - 1:
            reason = "risk boundary"
        elif (
            volume[j].max() > rules["max_clip"]
            or rules["seconds"] * (rules["max_actions_per_sec"] - rules["reserve"]) < 1
        ):
            reason = "clip or pacing"
        if reason:
            result = PaperExchange(fee, rules).run(opens, closes, row, unavailable)
            result.fallback = reason
        else:
            result = PathResult(
                equity[j],
                row,
                int(crossing[j].sum()),
                costs[j].sum(),
                int(volume[j].sum() + abs(row[-1])),
                int(np.count_nonzero(volume[j]) + (row[-1] != 0)),
                backend="matrix",
            )
        results.append(result)
    return results


def compare(a, b):
    np.testing.assert_array_equal(a.positions, b.positions)
    np.testing.assert_allclose(a.equity / a.equity[0], b.equity / b.equity[0], atol=1e-9, rtol=0)
    np.testing.assert_allclose(a.returns, b.returns, atol=1e-9, rtol=0)
    if (a.trades, a.fill_count, a.turnover) != (b.trades, b.fill_count, b.turnover):
        raise AssertionError("Execution counters diverged")
    np.testing.assert_allclose(a.fees, b.fees, atol=1e-6, rtol=0)
