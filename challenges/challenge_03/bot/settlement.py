"""Compare the captured trade journal, the frozen policy and the team's result."""

import argparse
import json

import numpy as np
import pandas as pd

from harness.common import BARS, read, write
from harness.metrics import summary
from harness.sim import PaperExchange

from .adaptive import MIN_SCORE, WINDOW, performance, warm, weekday_signal
from .adaptive import RULE as ADAPTIVE
from .context import PREVIOUS, RULE, VOL_BP, opening_vote
from .context_check import release_id
from .feature_check import fingerprint
from .live import SESSIONS, checked_plan
from .research import gains


def reconcile(folder):
    history, plan = checked_plan()
    saved = read(folder / "selection.json")
    if saved["lock"] != plan["lock"] or saved["rule"] not in ("staged", PREVIOUS, RULE, ADAPTIVE):
        raise ValueError("Unexpected plan")
    if saved["rule"] == PREVIOUS and saved["fingerprint"] != fingerprint():
        raise ValueError("Different pre-open policy")
    if saved["rule"] == RULE and saved["fingerprint"] != release_id():
        raise ValueError("Different context policy")
    if saved["rule"] == ADAPTIVE and saved["fingerprint"] != plan["fingerprint"]:
        raise ValueError("Different news policy")
    data = [json.loads(s) for s in (folder / "events.jsonl").read_text().splitlines()]
    ticks = {e["message"]["step"]: e["message"] for e in data if e["kind"] == "tick"}
    signals = {e["step"]: e for e in data if e["kind"] == "decision"}
    orders = {e["request_id"]: e for e in data if e["kind"] == "intent"}
    fills = [e for e in data if e["kind"] == "fill"]
    confirmed = {
        e["request_id"]
        for e in data
        if e["kind"] in ("veto", "refusal", "fill") and e.get("request_id")
    }
    report = dict(
        steps=len(ticks),
        decisions=len(signals),
        orders=len(orders),
        acknowledged=len(fills),
        unknown=sorted(orders.keys() - confirmed),
        refusals=sum(e["kind"] == "refusal" for e in data),
        stale=sum(e["kind"] == "skipped" for e in data),
        recovered=sum(bool(t.get("recovered")) for t in ticks.values()),
        missing=sorted(set(range(BARS)) - ticks.keys()),
    )
    if fills:
        report["order_rtt_ms"] = np.percentile([e["rtt_ms"] for e in fills], [50, 95, 100])
    for name in ("team_result", "result"):
        if (folder / f"{name}.json").exists():
            report[name] = read(folder / f"{name}.json")
    if not report["missing"]:
        # Independent day-level computation from the actual open-eligible headlines.
        p0 = float(history.bars.close.iloc[-1])
        closes = np.array([ticks[i]["mid"] for i in range(BARS)])
        opens = np.r_[p0, closes[:-1]]
        prior = (history.bars.close / history.bars.open - 1).tail(120).to_numpy()
        changes = np.r_[prior, closes / opens - 1] * 10000
        target = np.zeros(BARS, int)
        first = next(e["news"] for e in data if e["kind"] == "initial")
        scores = warm(history) if saved["rule"] == ADAPTIVE else []
        volume_history = (
            history.bars.volume_lots.to_numpy()[-240:].reshape(20, 12)[:, :3].sum(1).tolist()
        )
        dates = pd.bdate_range(history.bars.index[-1].normalize() + pd.offsets.BDay(1), periods=170)
        for day in range(170):
            j = day * 12
            batch = ticks[j - 1]["news"] if day else first
            sides = []
            for cat in ("MACRO", "TRADE_POLICY"):
                sides.append(
                    sum(
                        (1 if ev["sentiment"] == "positive" else -1)
                        for ev in (batch or [])
                        if ev["category"] == cat and ev["window"] in ("pre_open", "after_close")
                    )
                )
            if saved["rule"] == ADAPTIVE:
                data_window = np.array(scores[-WINDOW:])
                active = data_window.std(ddof=1) > 0 and (
                    data_window.mean() * np.sqrt(WINDOW) > MIN_SCORE * data_window.std(ddof=1)
                )
                wd = weekday_signal(dates[day].strftime("%Y-%m-%d 08:00"), batch or [])
                direction = int(sum(np.sign(sides)))
                surprise = sum(
                    any(
                        (e["category"], e["window"], e["sentiment"]) == pattern
                        for e in (batch or [])
                    )
                    for pattern in [
                        ("PRODUCTION", "pre_open", "negative"),
                        ("GEOPOLITICS", "after_close", "positive"),
                    ]
                )
                raw = direction + (surprise if direction >= 0 else 0) + (wd if active else 0)
                cap = 1 if changes[j : j + 120].std(ddof=1) > VOL_BP else 2
                target[max(j, 1) : j + 12] = np.clip(raw, -cap, cap)
                volumes = [ticks[k].get("volume") for k in range(j, j + 3)]
                total = (
                    sum(volumes)
                    if all(isinstance(v, (float, int)) and 0 <= v < float("inf") for v in volumes)
                    else None
                )
                if (
                    total is not None
                    and None not in volume_history[-20:]
                    and total > np.median(volume_history[-20:])
                    and (closes[j + 2] - opens[j]) * raw > 0
                    and abs(raw) == 1
                    and cap == 2
                ):
                    target[j + 3 : j + 12] = raw * 2
                volume_history.append(total)
                scores.append(performance(wd, opens[j], closes[j + 11]))
                continue
            if sides[0] * sides[1] > 0:
                target[j + 1 : j + 6] = np.sign(sides[0])
                target[j + 6 : j + 12] = 2 * np.sign(sides[0])
            if saved["rule"] in (PREVIOUS, RULE):
                pre = [e for e in (batch or []) if e["window"] == "pre_open"]
                macro = sum(
                    1 if e["sentiment"] == "positive" else -1
                    for e in pre
                    if e["category"] == "MACRO"
                )
                rare = any(
                    e["category"] == "PRODUCTION" and e["sentiment"] == "negative" for e in pre
                )
                day_target = target[j + 1 : j + 12]
                day_target[:] = np.clip(day_target + np.sign(macro) + int(rare), -2, 2)
                if saved["rule"] == RULE:
                    cap = 1 if changes[j : j + 120].std(ddof=1) > VOL_BP else 2
                    day_target[:] = np.clip(day_target + opening_vote(batch or []), -cap, cap)
        report["target_mismatches"] = [
            i for i, s in signals.items() if s["target"] != target[i + 1]
        ]
        expected = PaperExchange().run(opens, closes, target)
        actual = PaperExchange()
        for i, price in enumerate(closes):
            for e in fills:
                if e["step"] == i - 1:
                    sign = 1 if orders[e["request_id"]]["side"] == "buy" else -1
                    for fill in e["response"]["fills"]:
                        # Paper fills carry signed lots. Broker fills may use unsigned lots.
                        actual.fill(i, sign * abs(fill["qty"]), opens[i], price=fill["price"])
            actual.mark(price)
        observed = actual.finish(closes[-1])
        report["ideal"] = summary(expected)
        report["acknowledged_path"] = summary(observed)
        report["acknowledged_equity"] = observed.equity[-1]
        report["different_lot_bars"] = int(sum(observed.positions != expected.positions))
        report["acknowledged_wins"] = int(sum(gains(observed) > 0))
        if report.get("team_result"):
            report["difference_usd"] = report["team_result"]["equity"] - observed.equity[-1]
        pd.DataFrame(
            dict(
                target=target,
                held=observed.positions,
                ideal=expected.equity[1:],
                confirmed=observed.equity[1:],
            )
        ).to_csv(folder / "attribution.csv", index=False)
    write(folder / "reconciliation.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session_id")
    session = parser.parse_args().session_id
    if not session.isalnum():
        raise ValueError("Invalid session")
    print(reconcile(SESSIONS / session))
