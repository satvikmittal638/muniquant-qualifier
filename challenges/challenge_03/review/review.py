"""Reproduce the December 18 qualifier postmortem locally. No broker calls."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from challenges.challenge_03.bot.adaptive import RULE, AdaptivePolicy, warm
from challenges.challenge_03.bot.adaptive_check import candidates
from challenges.challenge_03.bot.context_check import STARTS
from challenges.challenge_03.bot.feature_check import paired
from challenges.challenge_03.bot.research import frame, gains, hold, run, source
from challenges.challenge_03.bot.verify import boot
from harness.common import BARS, ROOT, read, write
from harness.data import History
from harness.metrics import sharpe, summary
from harness.sim import PaperExchange, matrix_eval

OUT = Path(__file__).resolve().parent
SESSION = ROOT / "challenges/challenge_03/bot/sessions/20261224T175115Z"
LIVE = 18792


def tape():
    h = source(True)
    events = [json.loads(s) for s in (SESSION / "events.jsonl").read_text().splitlines()]
    ticks = [x["message"] for x in events if x["kind"] == "tick"]
    initial = next(x["news"] for x in events if x["kind"] == "initial")
    assert [t["step"] for t in ticks] == list(range(BARS))
    dt = pd.to_datetime([t["qualifier"]["bar"] for t in ticks])
    mid = np.array([t["mid"] for t in ticks])
    b = pd.DataFrame(
        dict(
            open=np.r_[h.bars.close.iat[-1], mid[:-1]],
            close=mid,
            volume_lots=[x["volume"] for x in ticks],
        ),
        index=dt,
    )
    assert len(h.bars) == LIVE and b.index[0].hour == 8
    news = pd.DataFrame(initial + [n for t in ticks for n in t["news"]])
    for col in ["timestamp", "tradable_from_bar"]:
        news[col] = pd.to_datetime(news[col])
    # The saved initial snapshot already includes pending history items.
    n = pd.concat([h.news[h.news.tradable_from_bar < dt[0]], news], ignore_index=True)
    combined = History(pd.concat([h.bars, b]), n, h.audit, h.root)
    policy = AdaptivePolicy(h.bars, ticks[0]["qualifier"]["bar"], initial, warm(h))
    plans = [0]
    for msg in ticks:
        out = policy.on_bar(msg)
        if out is not None:
            plans.append(out[RULE])
    np.testing.assert_array_equal(plans, pd.read_csv(SESSION / "attribution.csv").target)
    return combined, events, ticks, np.array(plans)


def alternatives(h):
    frozen = candidates(h)
    d = frame(h)
    n = h.news

    def flag(cat, win, sign):
        items = n[(n.category == cat) & (n.window == win) & (n.sentiment == sign)]
        return d.index.isin(items.tradable_from_bar).astype(int)

    geo = flag("GEOPOLITICS", "after_close", "positive")
    pro = flag("PRODUCTION", "pre_open", "negative")
    macro = d.m.to_numpy(int)
    trade = d.t.to_numpy(int)
    net = macro + trade
    rare = (geo + pro) * (net >= 0)
    shadow = d.weekday * d.day_bp - 5 * d.weekday.abs()
    recent = shadow.shift().rolling(120)
    score = (120**0.5 * recent.mean() / recent.std()).to_numpy()
    wk = d.weekday.to_numpy(int) * (score > 3)
    opens = h.bars.open.to_numpy()[::12]
    move = h.bars.close.to_numpy()[2::12] - opens
    vol = h.bars.volume_lots.to_numpy().reshape(-1, 12)[:, :3].sum(axis=1)
    ref = pd.Series(vol).rolling(20).median().shift().to_numpy()
    limit = np.where(d.risk > 60, 1, 2)

    def plan(signal, volume=True, cap=limit):
        size = np.clip(signal, -cap, cap)
        q = hold(size, 0)
        if volume:
            confirm = (vol > ref) & (size * move > 0) & (abs(size) == 1) & (cap >= 2)
            q += hold(size * confirm, 3)
        return q

    primary = net + rare + wk
    np.testing.assert_array_equal(plan(primary), frozen[RULE])
    increase = frozen[RULE] - frozen["adaptive_open"]
    rare_day = (net == 0) & (rare > 0) & (wk == 0)
    only_rare = np.repeat(rare_day, 12)
    tests = {
        "selected": frozen[RULE],
        "previous": frozen["news_context"],
        "no_volume": frozen["adaptive_open"],
        "no_calendar": plan(primary - wk),
        "calendar_always": plan(primary - wk + d.weekday.to_numpy()),
        "no_rare": plan(net + wk),
        "no_production": plan(net + wk + geo * (net >= 0)),
        "no_geopolitics": plan(net + wk + pro * (net >= 0)),
        "cap_one": plan(primary, cap=1),
        "no_volume_or_rare": plan(net + wk, False),
        "no_rare_increase": frozen[RULE] - increase * only_rare,
        "no_standalone_rare": plan(net + wk + rare * (~rare_day)),
        "rare_as_confirmation": plan(net + wk + rare * (net > 0), False),
        "agreement_calendar": plan(2 * d.pair.to_numpy(int) + wk),
        "no_calendar_no_volume": plan(primary - wk, False),
        "agreement_only": plan(2 * d.pair.to_numpy(int)),
        "consensus_only": plan(net),
        "macro_only": plan(macro),
        "trade_only": plan(trade),
        "long_only": np.maximum(0, frozen[RULE]),
        "short_only": np.minimum(0, frozen[RULE]),
        "long_passive": np.ones(len(h.bars), int),
    }
    meta = pd.DataFrame(
        dict(
            macro=macro,
            trade=trade,
            consensus=net,
            geo=geo,
            production=pro,
            rare=rare,
            calendar=wk,
            calendar_score=score,
            cap=limit,
            volume3=vol,
            reference=ref,
            move3=move,
            vol_increase=tests["selected"][3::12] != tests["no_volume"][3::12],
        ),
        index=d.index,
    )
    return tests, meta


def score(h, plans):
    rows = []
    for i, start in enumerate([*STARTS, LIVE], 1):
        b = h.bars.iloc[start : start + BARS]
        q = np.stack([x[start : start + BARS] for x in plans.values()])
        q[:, 0] = 0
        for scenario, fee, delay in [
            ("base", 2.5, 0),
            ("stress", 5.0, 1),
            ("double", 5.0, 0),
            ("delayed", 2.5, 1),
        ]:
            x = np.roll(q, delay, axis=1)
            x[:, 0] = 0
            paths = matrix_eval(b.open.to_numpy(), b.close.to_numpy(), x, fee)
            for name, path in zip(plans, paths, strict=True):
                rows.append(
                    dict(
                        fold=i,
                        start=b.index[0].date(),
                        scenario=scenario,
                        rule=name,
                        pnl=path.equity[-1] - 1e6,
                        sr=sharpe(path.returns),
                        trades=path.trades,
                        dd=summary(path)["drawdown_pct"],
                        fees=path.fees,
                        mean=path.returns.mean(),
                        second=np.mean(path.returns**2),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "folds.csv", index=False)
    stats = []
    for (case, rule), part in table.groupby(["scenario", "rule"]):
        for group, folds in [
            ("early", range(1, 6)),
            ("recent", range(6, 9)),
            ("history", range(1, 9)),
            ("live", [9]),
        ]:
            df = part[part.fold.isin(folds)]
            avg = df["mean"].mean()
            var = (df.second.mean() - avg**2) * (BARS * len(df)) / (BARS * len(df) - 1)
            stats.append(
                dict(
                    case=case,
                    rule=rule,
                    sample=group,
                    sr=avg * np.sqrt(3024 / var) if var > 0 else np.nan,
                    pnl=df.pnl.sum(),
                    worst_sr=df.sr.min(),
                    worst_dd=df.dd.max(),
                    trades=df.trades.sum(),
                )
            )
    pd.DataFrame(stats).to_csv(OUT / "comparisons.csv", index=False)


def journal(b, events, ticks, plan):
    book = PaperExchange()
    groups = {x["step"]: x for x in events if x["kind"] == "fill"}
    orders = {x["step"]: x for x in events if x["kind"] == "intent"}
    decisions = {x["step"]: x for x in events if x["kind"] == "decision"}
    logged = [x for x in events if x["kind"] == "tick"]
    assert len(groups) == len(orders) == 91 and orders.keys() == groups.keys()
    for i, bar in enumerate(b.itertuples()):
        if i - 1 in orders:
            intent, fill = orders[i - 1], groups[i - 1]
            assert intent["request_id"] == fill["request_id"]
            for f in fill["response"]["fills"]:
                book.fill(
                    i,
                    abs(f["qty"]) * (1 if intent["side"] == "buy" else -1),
                    bar.open,
                    price=f["price"],
                )
        book.mark(bar.close)
    actual = book.finish(b.close.iat[-1])
    official = read(SESSION / "team_result.json")
    assert actual.trades == official["trades"] and actual.equity[-1] == official["equity"]
    assert round(sharpe(actual.returns), 2) == official["sharpe"]
    archived = pd.read_csv(SESSION / "attribution.csv")
    np.testing.assert_allclose(actual.equity[1:], archived.confirmed, rtol=0, atol=0.0001)
    ideal = run(b, plan)
    held = run(b, actual.positions)
    lines = []
    for i in range(1, len(plan)):
        if plan[i] == actual.positions[i] and i - 1 not in orders and i - 1 in decisions:
            continue
        tick = ticks[i - 1]
        order = orders.get(i - 1)
        extra = dict()
        if order:
            fill = groups[i - 1]
            side = 1 if order["side"] == "buy" else -1
            expected = b.open.iloc[i] * (1 + side * 0.00025)
            px = fill["response"]["fills"][0]["price"]
            extra = dict(
                order=order["side"],
                qty=order["qty"],
                rtt_ms=fill["rtt_ms"],
                ideal_price=expected,
                fill_price=px,
                intent_age_ms=(order["wall"] - tick["ts"]) * 1000,
                fill_vs_model_usd=(expected - px) * side * order["qty"] * 25,
            )
        lines.append(
            dict(
                step=i - 1,
                bar=b.index[i],
                target=plan[i],
                held=actual.positions[i],
                feed_age_ms=1000 * (logged[i - 1]["wall"] - tick["ts"]),
                decision_age_ms=1000 * (decisions.get(i - 1, {}).get("wall", np.nan) - tick["ts"]),
                gross_impact=(actual.positions[i] - plan[i])
                * 25
                * (b.close.iat[i] - b.open.iat[i]),
                **extra,
            )
        )
    execs = pd.DataFrame(lines)
    execs.to_csv(OUT / "execution.csv", index=False)
    gross = execs.gross_impact.sum()
    saved = ideal.fees - held.fees
    residual = execs.fill_vs_model_usd.sum()
    np.testing.assert_allclose(
        gross + saved + residual, actual.equity[-1] - ideal.equity[-1], atol=0.00001
    )
    return (
        actual,
        ideal,
        dict(
            gross_position_impact=gross,
            cost_difference=saved,
            fill_price_impact=residual,
            matched_positions_pnl=held.equity[-1] - 1e6,
            matched_positions_sr=sharpe(held.returns),
        ),
    )


def volume_audit(h, events, plans, meta, ideal):
    b = h.bars.iloc[LIVE:]
    vol = b.volume_lots.to_numpy()
    orders = np.zeros(BARS)
    for e in events:
        if e["kind"] == "intent":
            orders[e["step"] + 1] = e["qty"]
    live = plans["selected"][LIVE:].copy()
    base = plans["no_volume"][LIVE:].copy()
    extra = live - base
    rows = []
    for i in np.flatnonzero(extra[3::12]):
        minus = live.copy()
        day = slice(12 * i, 12 * i + 12)
        minus[day] = base[day]
        path = run(b, minus)
        rows.append(
            dict(
                day=b.index[i * 12].date(),
                source="rare" if meta.consensus.iat[i] == 0 else "core",
                volume=meta.volume3.iat[i],
                reference=meta.reference.iat[i],
                incremental_pnl=ideal.equity[-1] - path.equity[-1],
            )
        )
    boosts = pd.DataFrame(rows)
    boosts.to_csv(OUT / "sizing.csv", index=False)
    np.testing.assert_allclose(
        boosts.incremental_pnl.sum(), ideal.equity[-1] - run(b, base).equity[-1], atol=0.01
    )
    agg = vol.reshape(-1, 12)[:, :3].sum(1)
    ex = (vol - orders).reshape(-1, 12)[:, :3].sum(1)
    high_start = h.bars.volume_lots.iloc[LIVE - 240 : LIVE].to_numpy().reshape(-1, 12)[:, :3].sum(1)
    hourly = pd.DataFrame(
        dict(
            hour=np.arange(8, 20),
            prior=h.bars.volume_lots.iloc[LIVE - BARS : LIVE].to_numpy().reshape(-1, 12).mean(0),
            live=vol.reshape(-1, 12).mean(0),
            minus_submitted=(vol - orders).reshape(-1, 12).mean(0),
        )
    )
    hourly.to_csv(OUT / "volume.csv", index=False)
    sensitivity = []
    for name, values in [("raw", agg), ("subtract_quantity", ex), ("live_only", agg)]:
        span = values if name == "live_only" else np.r_[high_start, values]
        m = pd.Series(span).shift().rolling(20).median().to_numpy()[-170:]
        pos = base[1::12]
        confirm = (
            (values > m)
            & (meta.move3.to_numpy() * pos > 0)
            & (abs(pos) == 1)
            & (meta.cap.to_numpy() == 2)
        )
        q = base + hold(pos * confirm, 3)
        if name == "raw":
            np.testing.assert_array_equal(q, live)
        res = run(b, q)
        sensitivity.append(
            dict(
                rule=name, increases=confirm.sum(), pnl=res.equity[-1] - 1e6, sr=sharpe(res.returns)
            )
        )
    return dict(
        sensitivity=sensitivity,
        quantity_above_volume=sum(vol < orders),
        mean_without_order=vol[orders == 0].mean(),
        mean_with_order=vol[orders > 0].mean(),
        mean_less_quantity=(vol - orders)[orders > 0].mean(),
    )


def uncertainty(b, plans):
    results = []
    chosen = run(b, plans["selected"][LIVE:])
    for name in (
        "no_standalone_rare",
        "previous",
        "no_rare",
        "no_volume",
        "no_rare_increase",
        "agreement_only",
        "no_volume_or_rare",
    ):
        path = run(b, plans[name][LIVE:])
        for block in [5, 10]:
            data = paired([chosen.returns], [path.returns], block)
            lo, hi = data["delta_interval"]
            results.append(
                dict(
                    rule=name,
                    days=block,
                    lift=sharpe(path.returns) - sharpe(chosen.returns),
                    low=lo,
                    high=hi,
                    fraction_higher=data["fraction_higher"],
                )
            )
    pd.DataFrame(results).to_csv(OUT / "uncertainty.csv", index=False)


def ledger(b, actual, trade, meta):
    s = np.sign(actual.positions)
    first = np.flatnonzero((s != 0) & (s != np.roll(s, 1)))
    last = np.flatnonzero((s != 0) & (s != np.roll(s, -1)))
    assert len(first) == len(last) == len(trade)
    rows = []
    for i, (a, z, pnl) in enumerate(zip(first, last, trade, strict=True), 1):
        day = meta.iloc[a // 12]
        rows.append(
            dict(
                number=i,
                first_held_bar=b.index[a],
                last_held_bar=b.index[z],
                side="long" if s[a] > 0 else "short",
                opening_signal=day.bucket,
                bars=z - a + 1,
                peak_lots=max(abs(actual.positions[a : z + 1])),
                volume_signal=bool(meta.iloc[a // 12 : z // 12 + 1].vol_increase.any()),
                settlement=z == BARS - 1,
                pnl=round(float(pnl), 2),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "round_trips.csv", index=False)


def main():
    h, events, ticks, targets = tape()
    plans, meta = alternatives(h)
    score(h, plans)
    b = h.bars.iloc[LIVE:]
    live = plans["selected"][LIVE:].copy()
    live[0] = 0
    np.testing.assert_array_equal(live, targets)
    actual, ideal, bridge = journal(b, events, ticks, targets)
    daily = meta.tail(170).copy()
    for key, path in [("actual", actual), ("ideal", ideal)] + [
        (name, run(b, v[LIVE:])) for name, v in plans.items() if name != "selected"
    ]:
        daily[key] = np.diff(path.equity).reshape(-1, 12).sum(1)
    daily["bucket"] = np.select(
        [abs(daily.consensus) == 2, abs(daily.consensus) == 1, daily.rare > 0, daily.calendar != 0],
        ["agreement", "single", "rare_only", "calendar_only"],
        default="inactive",
    )
    daily.to_csv(OUT / "days.csv", index_label="date")
    volume = volume_audit(h, events, plans, daily, ideal)
    uncertainty(b, plans)
    trade = gains(actual)
    ledger(b, actual, trade, daily)
    write(
        OUT / "audit.json",
        dict(
            actual=summary(actual),
            ideal=summary(ideal),
            bridge=bridge,
            volume=volume,
            bootstrap=boot(actual.returns, 4218),
            wins=sum(trade > 0),
            without_top3=np.sort(trade)[:-3].sum(),
            training_volume=h.bars.volume_lots.iloc[LIVE - BARS : LIVE].mean(),
            feed_volume=b.volume_lots.mean(),
        ),
    )
    print("Matched official equity, Sharpe and trades. Matched all 2,040 targets.")
    print(bridge)


if __name__ == "__main__":
    main()
