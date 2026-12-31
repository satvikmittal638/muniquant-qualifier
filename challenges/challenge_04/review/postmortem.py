"""Read-only session accounting. Reproduce with python -m challenges.challenge_04.review.postmortem."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from challenges.challenge_04.bot.policy import Policy as Original
from challenges.challenge_04.bot.research import P
from challenges.challenge_04.lab.links import links
from challenges.challenge_04.lab.policy import RULE, Policy
from challenges.challenge_04.lab.tapes import view
from harness.metrics import sharpe
from harness.sim import PaperExchange

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent / "lab/sessions/20261225T070052.849724Z"


def variants(tab):
    s = links(None, None, tab, None)
    raw = (
        s["pair"][::12]
        + 2 * tab["INVE_aft+"].gt(0).values
        - tab["INVE_int+"].shift().gt(0).values
        + s["GT"][::12]
    )

    def lots(x):
        return x.clip(-2, 2).repeat(12)

    np.testing.assert_array_equal(lots(raw + np.sign(s["ES"][::12])), s[RULE])
    warning = tab["INVE_int+"].shift().gt(0).values
    stock = 2 * tab["INVE_pre-"].gt(0).values - 1
    revision = tab["INVE_aft+"].gt(0).values
    old_core = np.minimum(2 - 2 * warning, stock + revision)
    new_morning = np.minimum(2 - 2 * warning, s["pair"][::12] + revision)
    return dict(
        original=s["v1"],
        original_without_demand=lots(old_core),
        changed_morning=lots(new_morning),
        morning=s["pair"],
        inventory=s["strong"],
        without_energy=lots(raw),
        without_energy_trade=lots(raw + s["EG"][::12]),
        without_energy_geo=lots(raw + s["ET"][::12]),
        deployed=s[RULE],
    ), s["ET"][::12]


def run():
    events = [json.loads(line) for line in (ROOT / "events.jsonl").read_text().splitlines()]

    def rows(k):
        return [x for x in events if x["kind"] == k]

    result = json.loads((ROOT / "result.json").read_text())["result"]
    ready = rows("ready")[0]
    ticks = [x["message"] for x in rows("tick")]
    assert [x["step"] for x in ticks] == list(range(2040))
    assert not ready["previous"]
    dates = pd.to_datetime([x["qualifier"]["bar"] for x in ticks])
    days = dates[::12].normalize()
    mid = np.array([x["mid"] for x in ticks])
    op = np.r_[pd.read_csv(P / "prices_hourly.csv").close.iat[-1], mid[:-1]]
    news = pd.DataFrame(ready["news"] + [v for m in ticks for v in m["news"]])
    news["day"] = pd.to_datetime(news.tradable_from_bar).dt.normalize()
    news["k"] = (
        news.category.str[:4]
        + "_"
        + news.window.str[:3]
        + np.where(news.sentiment == "positive", "+", "-")
    )
    tab = news.groupby(["day", "k"]).size().unstack(fill_value=0).reindex(days, fill_value=0)
    plans, et = variants(tab)
    for values in plans.values():
        values[0] = 0
    for key, cls in [("original", Original), ("deployed", Policy)]:
        state = cls(ready["first"], ready["news"], ready["previous"])
        targets = [0] + [v for msg in ticks if (v := state.tick(msg)) is not None]
        np.testing.assert_array_equal(targets, plans[key])
    decisions = rows("decision")
    np.testing.assert_array_equal(plans["deployed"], [0] + [x["target"] for x in decisions])
    held = np.array([0] + [x["held"] for x in decisions])
    cost = np.zeros(len(ticks))
    positions = np.zeros_like(held)
    checks = []
    for order, ack in zip(rows("intent"), rows("fill"), strict=True):
        assert order["request_id"] == ack["request_id"]
        i = order["step"]
        side = 1 if order["side"] == "buy" else -1
        fills = ack["response"]["fills"]
        qty = sum(x["qty"] for x in fills)
        assert qty == order["qty"]
        positions[i + 1] = side * qty
        price = sum(x["qty"] * x["price"] for x in fills) / qty
        cost[i + 1] = side * qty * 25 * (price - mid[i])
        checks.append(
            dict(
                bar=dates[i + 1],
                lots=side * qty,
                price=price,
                reference_mid=mid[i],
                cost=cost[i + 1],
                rtt_ms=ack["rtt_ms"],
            )
        )
    np.testing.assert_array_equal(positions.cumsum(), held)
    gross = held * (mid - op) * 25
    net = gross - cost
    equity = 1e6 + net.cumsum()
    assert abs(equity[-1] - result["equity"]) < 1e-6
    assert round(sharpe(net / (equity - net)), 2) == result["sharpe"]
    assert len(checks) == result["fills"]
    pd.DataFrame(checks).to_csv(OUT / "fills.csv", index=False)
    daily = pd.DataFrame(index=days)
    daily["actual"] = net.reshape(-1, 12).sum(1)
    daily["target"] = plans["deployed"][1::12]
    daily["move_bps"] = (mid[11::12] / op[::12] - 1) * 1e4
    daily["energy_trade"] = et
    summary = []
    for key, q in plans.items():
        sim = PaperExchange().run(op, mid, q)
        assert not sim.rejected
        daily[key] = np.diff(sim.equity).reshape(-1, 12).sum(1)
        summary.append(
            dict(
                rule=key,
                net=daily[key].sum(),
                cost=sim.fees,
                sharpe=sharpe(sim.returns),
                trades=sim.trades,
                days_different=np.sum(q[1::12] != daily.target),
            )
        )
    daily["energy_trade_delta"] = daily.deployed - daily.without_energy_trade
    daily["delta_lots"] = daily.target - plans["without_energy_trade"][1::12]
    daily.to_csv(OUT / "days.csv", index_label="date")
    daily.loc[
        et != 0,
        ["energy_trade", "target", "delta_lots", "move_bps", "actual", "energy_trade_delta"],
    ].to_csv(OUT / "energy_trade.csv", index_label="date")
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "replay.csv", index=False)
    print(summary.round(2).to_string(index=False))
    print("gross, cost, net", gross.sum(), cost.sum(), net.sum())
    print("two deviations", np.where(held != plans["deployed"])[0])
    print("largest daily losses", daily.actual.nsmallest(4))
    print(
        "three worst incremental days removed",
        daily.energy_trade_delta.sort_values().iloc[3:].sum(),
    )
    print("ET gross effect", np.sum(daily.delta_lots * (mid[11::12] - op[::12])) * 25)
    print("peak to trough", max(1 - equity / np.maximum.accumulate(np.r_[1e6, equity])[1:]))
    historical, _, counts, moves = view(P)
    assert historical.index[-1] < dates[0]
    samples = []
    for label, table, ret in [
        ("Older 1020", counts.iloc[36:-510], moves.iloc[36:-510]),
        ("Prior 510", counts.iloc[-510:], moves.iloc[-510:]),
        ("Live 170", tab, daily.move_bps),
    ]:
        _, sig = variants(table)
        groups = 2 * table["INVE_pre-"].gt(0).astype(int) + table["INVE_pre+"].gt(0)
        for i, kind in enumerate(
            ["Neither", "Positive only", "Negative only", "Both", "Energy × trade"]
        ):
            vals = ret[groups == i] if i < 4 else (ret * sig)[sig != 0]
            samples.append(
                dict(
                    period=label,
                    group=kind,
                    n=len(vals),
                    mean=vals.mean(),
                    se=vals.sem(),
                    up=(vals > 0).sum(),
                )
            )
    samples = pd.DataFrame(samples)
    samples.to_csv(OUT / "signals.csv", index=False)
    print(samples.tail(10).round(1).to_string(index=False))
    plot(daily, samples)


def plot(daily, samples):
    fig, axes = plt.subplots(
        3, 1, figsize=(10, 9.1), height_ratios=[1.4, 1, 1], layout="constrained"
    )
    fig.suptitle("Dec18-News   /   170 game days", fontsize=16, fontweight="bold")
    a = axes[0]
    for k, label, c in [
        ("original", "Original bot replay", "#117b65"),
        ("without_energy_trade", "Replay without energy × trade", "#335fa0"),
        ("actual", "Actual result", "#b4382f"),
    ]:
        v = daily[k].cumsum() / 1000
        a.plot(daily.index, v, label=f"{label}  {v.iloc[-1]:+.2f}k", c=c, lw=2)
    a.legend(frameon=False, loc="upper left", fontsize=9)
    a.set_title("Cumulative P&L ($ thousands)  •  replays assume 2.5 bp per side", fontsize=11)
    a = axes[1]
    for i, (period, c) in enumerate([("Prior 510", "#335fa0"), ("Live 170", "#b4382f")]):
        z = samples[samples.period == period]
        a.bar(
            np.arange(5) + 0.18 * (2 * i - 1),
            z["mean"],
            yerr=z.se,
            width=0.35,
            color=c,
            label=period,
            capsize=3,
        )
    a.set_xticks(np.arange(5), z.group)
    a.legend(frameon=False, fontsize=9)
    a.set_title(
        "Average daily move by morning inventory labels and signed energy × trade return (bp, ±1 SE)",
        fontsize=10,
    )
    a = axes[2]
    z = daily[daily.energy_trade != 0]
    vals = z.move_bps * z.energy_trade
    a.bar(range(len(z)), vals, color=np.where(vals > 0, "#117b65", "#b4382f"))
    a.set_xticks(range(len(z)), z.index.strftime("%d %b"), rotation=35, ha="right", fontsize=8)
    a.set_title(
        "All 15 energy × trade signals   •   signed market move before costs (bp)", fontsize=11
    )
    for a in axes:
        a.grid(axis="y", alpha=0.22)
        a.set_axisbelow(True)
        a.axhline(0, color="#373e49", lw=0.7)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "review.png", dpi=110)


if __name__ == "__main__":
    run()
