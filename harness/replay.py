"""Bar by bar replay with the same feature state and clock used by the online adapter."""

from collections import defaultdict
from time import perf_counter

import numpy as np

from .clock import grouped, next_bar, stamp
from .common import BARS, read, write
from .features import FeatureState, build
from .sim import PaperExchange, compare
from .strategies import RULES
from .strategy import StrategyEngine, scores, targets
from .validate import score_block, simulate, traces


def warm(history, end):
    events = grouped(history.news)
    state = FeatureState(float(history.bars.open.iloc[0]))
    for bar in history.bars.iloc[:end].itertuples():
        t = stamp(bar.Index)
        state.decision(t, events.get(t, ()))
        state.close(float(bar.close), bar.volume_lots)
    return state


class StreamEngine:
    """Consume each closed bar once. A decision applies to the following bar."""

    def __init__(self, state, model, names, first, initial):
        self.state = state
        self.model = model
        self.engines = {name: StrategyEngine(name) for name in names}
        self.expected = first
        self.step = -1
        self.pred = np.zeros(1)
        self.latencies = []
        self.prepare(first, initial)

    def prepare(self, when, news):
        row = self.state.decision(when, news)
        for k in ("single", "fresh", "failure", "breakout", "quiet"):
            row.setdefault(k, 0)
        x = {k: np.array([value], float) for k, value in row.items()}
        signal = scores(x, self.model, previous_prediction=self.pred)
        self.pred = signal.get("_prediction", self.pred)
        return signal

    def tick(self, msg, news=None):
        start = perf_counter()
        step = msg["step"]
        if step <= self.step:
            return None
        if step != self.step + 1:
            raise ValueError("Incomplete tick sequence")
        clock = msg.get("qualifier") or {}
        if clock.get("bar") and clock["bar"] != self.expected:
            raise ValueError("Unexpected game clock")
        self.state.close(float(msg["mid"]), msg["volume"])
        self.step = step
        if msg.get("finished") or step == BARS - 1:
            return None
        self.expected = next_bar(self.expected)
        if clock.get("next_bar") and self.expected != clock["next_bar"]:
            raise ValueError("Calendar drift")
        batch = msg.get("news", []) if news is None else news
        values = self.prepare(self.expected, batch)
        output = {
            name: engine.on_tick(step + 1, values[name][0], not msg.get("recovered"))
            for name, engine in self.engines.items()
        }
        self.latencies.append((perf_counter() - start) * 1000)
        return output


def tape(history, start):
    h = history.bars.iloc[start : start + BARS]
    batches = grouped(history.news)
    result = []
    for i, b in enumerate(h.itertuples()):
        bar = stamp(b.Index)
        upcoming = next_bar(bar)
        last = i == len(h) - 1
        result.append(
            dict(
                type="tick",
                round="offline",
                step=i,
                day=i // 12,
                seq=i * 2 + 3,
                state="finished" if last else "running",
                finished=last,
                qualifier=dict(bar=bar, next_bar=upcoming, bar_end=stamp(b.bar_end)),
                volume=b.volume_lots,
                mid=b.close,
                bid=b.close * 0.99975,
                ask=b.close * 1.00025,
                news=[] if last else batches.get(upcoming, []),
            )
        )
    first = stamp(h.index[0])
    return first, batches.get(first, []), result


def replay_block(history, start, model, names, table=None):
    first, initial, events = tape(history, start)
    engine = StreamEngine(warm(history, start), model, names, first, initial)
    desired = defaultdict(lambda: [0])
    for msg in events:
        decision = engine.tick(msg)
        if decision is not None:
            for name, value in decision.items():
                desired[name].append(value)
    bars = history.bars.iloc[start : start + BARS]
    if table is None:
        table = build(history)
    batch = score_block(table, start, model)
    paths = {}
    for name in names:
        vector = targets(name, batch[name])
        np.testing.assert_array_equal(desired[name], vector, err_msg=name)
        paths[name] = simulate(bars, vector, 2.5, exact=True)
        other = PaperExchange().run(bars.open.values, bars.close.values, desired[name])
        compare(paths[name], other)
    return paths, float(np.percentile(engine.latencies, 95))


def readiness(folder):
    """Bind all evidence to this plan. Offline checks never certify the live market."""

    def evidence(name):
        path = folder / (name + ".json")
        return read(path) if path.exists() else {}

    plan = read(folder / "plan.json")
    check = evidence("verification")
    prefix = evidence("selftest")
    mocks = [evidence(n) for n in ("mock_clean", "mock_faults")]
    gates = dict(
        replay=bool(check.get("parity") and check.get("plan") == plan["id"]),
        prefix=bool(prefix.get("prefix") and prefix.get("code") == plan["code"]),
        mock=all(
            m.get("plan") == plan["id"] and m.get("parity") is True for m in mocks
        ),
        selected=plan["rule"] != "flat",
        client=evidence("audit").get("client_matches") is True,
    )
    check.update(
        gates=gates,
        offline_gates_passed=all(gates.values()),
        limitations=[
            "Historical fills use the qualifier fee and timing model.",
            "Local decision times exclude transport and broker latency.",
            "Connected sessions require operator permission and a fresh server preflight.",
        ],
    )
    write(folder / "verification.json", check)
    return check


def verify(history, folder):
    plan = read(folder / "plan.json")
    write(folder / "verification.json", dict(plan=plan["id"], parity=False))
    model = plan["model"]
    table = build(history)
    # Test every rule on the last development block, even when the final choice was flat.
    start = plan["train_end"] - BARS
    names = list(RULES) if "clock" in model else ["N1", "C1", "P1", "X1"]
    dev = read(folder / "fold_plans" / f"{start}.json")
    _, p95 = replay_block(history, start, dev, names, table)
    name = plan["evaluated"]
    final, latency = replay_block(history, plan["train_end"], model, [name], table)
    signal = score_block(table, plan["train_end"], model)[name]
    bars = history.bars.iloc[plan["train_end"] :]
    expected = traces(bars, signal, targets(name, signal), final[name])
    for filename, csv in expected.items():
        if (folder / filename).read_text() != csv:
            raise ValueError(f"Replay differs from saved {filename}")
    check = dict(
        parity=True,
        verified=names,
        p95_ms=max(latency, p95),
        bars=BARS,
        trades=final[name].trades,
        plan=plan["id"],
    )
    write(folder / "verification.json", check)
    return readiness(folder)
