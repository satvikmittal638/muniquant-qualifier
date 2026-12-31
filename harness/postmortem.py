"""Replay the captured feed. Missing market bars remain explicit gaps."""

import csv
import io
import json
from collections import defaultdict
from copy import deepcopy

from .clock import grouped, merge_news, next_bar, stamp
from .common import BARS, read, write
from .replay import StreamEngine, warm
from .sim import PaperExchange


def reconcile(history, folder):
    plan = read(folder / "plan.json")
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    feed = [e["message"] for e in events if e["kind"] == "feed"]
    ticks = {e["step"]: e for e in feed if e["type"] == "tick"}
    missing = sorted(set(range(BARS)) - ticks.keys())
    decisions = {e["step"]: e for e in events if e["kind"] == "decision"}
    orders = {e["request_id"]: e for e in events if e["kind"] == "intent"}
    fills = defaultdict(list)
    reasons = {}
    unresolved_closes = set()
    for event in events:
        kind = event["kind"]
        step = event.get("step")
        if kind == "fill":
            side = orders[event["request_id"]]["side"]
            fills[step].extend((side, f) for f in event["response"]["fills"])
        elif kind == "flatten_requested":
            unresolved_closes.add(step)
            reasons[step] = "operator flatten"
        elif kind == "flatten_result":
            unresolved_closes.discard(step)
            # The close response has no side. Use the actual prior holding.
            fills[step].extend((None, f) for f in event["response"]["fills"])
        elif kind == "refusal":
            reasons[step] = "rate limit" if event["status"] == 429 else "refusal"
        elif kind == "veto":
            intent = orders.get(event.get("request_id"), {})
            reasons[intent.get("step", step)] = event["reason"]
    confirmed = {
        e["request_id"]
        for e in events
        if e["kind"] in ("fill", "refusal", "veto") and "request_id" in e
    }
    result = dict(
        missing=missing,
        recovered=sum(bool(t.get("recovered")) for t in ticks.values()),
        refusals=sum(e["kind"] == "refusal" for e in events),
        unknown=sorted(orders.keys() - confirmed),
        unresolved_closes=sorted(unresolved_closes),
    )
    if (folder / "result.json").exists():
        result["observed"] = read(folder / "result.json")
    if not missing:
        first = next_bar(stamp(history.bars.index[-1]))
        pending = grouped(history.news).get(first, [])
        for msg in feed:
            if msg["type"] == "snapshot":
                pending = merge_news(
                    pending, [e for e in msg.get("news", []) if e.get("tradable_from_bar") == first]
                )
        engine = StreamEngine(
            warm(history, len(history.bars)), plan["model"], [plan["rule"]], first, pending
        )
        received_engine = deepcopy(engine)
        actual, ideal, received = PaperExchange(), PaperExchange(), PaperExchange()
        ideal_target = received_target = 0
        rows = []
        for i in range(BARS):
            msg = ticks[i]
            price = ticks[i - 1]["mid"] if i else history.bars.close.iloc[-1]
            ideal.submit(i, ideal_target, price)
            if not i or not ticks[i - 1].get("recovered"):
                received.submit(i, received_target, price)
            for side, f in fills[i - 1]:
                if side is None:
                    if not actual.position:
                        result.setdefault("unattributed_closes", []).append(i - 1)
                        continue
                    side = "sell" if actual.position > 0 else "buy"
                actual.fill(i, f["qty"] * (1 if side == "buy" else -1), price, price=f["price"])
            for book in (ideal, received, actual):
                book.mark(msg["mid"])
            rows.append(
                dict(
                    step=i,
                    mid=msg["mid"],
                    recovered=bool(msg.get("recovered")),
                    ideal_lots=ideal.position,
                    received_lots=received.position,
                    confirmed_lots=actual.position,
                    ideal_equity=ideal.marks[-1],
                    received_equity=received.marks[-1],
                    confirmed_equity=actual.marks[-1],
                )
            )
            prediction = engine.tick(dict(msg, recovered=False))
            available = received_engine.tick(msg)
            if available:
                received_target = available[plan["rule"]]
            if prediction:
                ideal_target = prediction[plan["rule"]]
                saved = decisions.get(i, {})
                if ideal_target != saved.get("target") or ideal_target != saved.get("position"):
                    reason = (
                        "recovery"
                        if msg.get("recovered")
                        else "missing decision"
                        if not saved
                        else "signal/warm-up"
                        if ideal_target != saved.get("target")
                        else "execution"
                    )
                    result.setdefault(
                        "first_divergence",
                        dict(
                            step=i,
                            expected=ideal_target,
                            reason=reasons.get(i, reason),
                            decision=saved,
                        ),
                    )
        table = io.StringIO()
        writer = csv.DictWriter(table, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        write(folder / "reconciliation.csv", table.getvalue())
        for key, book in (("ideal", ideal), ("received", received), ("confirmed_only", actual)):
            path = book.finish(ticks[BARS - 1]["mid"])
            result[key] = dict(equity=path.equity[-1], trades=path.trades, fees=path.fees)
        if "observed" in result:
            result["unexplained_equity"] = (
                result["observed"]["equity"] - result["confirmed_only"]["equity"]
            )
    write(folder / "reconciliation.json", result)
    return result
