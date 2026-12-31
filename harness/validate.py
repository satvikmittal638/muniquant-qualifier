"""Walk-forward evaluation, validation-only ranking, then one locked final block."""

import time
from functools import partial

import numpy as np
import pandas as pd

from .common import BARS, RESEARCH, clean, digest, read, write
from .features import build
from .inference import analyse_panel
from .ledger import Registry, trial_count
from .metrics import sharpe, summary
from .portfolio import compare_blends
from .sim import SCENARIOS, PaperExchange, compare, matrix_eval, outage
from .strategies import FULL_CONTROLS, RULES, SPRINT_CONTROLS
from .strategy import columns, fit, horizon, scores, targets


def splits(length):
    minimum = RESEARCH["min_training_days"] * 12
    count = (length - minimum) // BARS
    if count < 3:
        raise ValueError("Insufficient data for training, two development folds and a sealed block")
    return list(range(length - count * BARS, length, BARS))


def check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Local research budget exhausted. Resume the run with --resume.")


def traces(bars, signal, desired, result):
    index = bars.index
    decisions = pd.DataFrame(
        dict(signal=signal, target=desired, held=result.positions, open=bars.open),
        index=index,
    )
    equity = pd.DataFrame(
        dict(equity=result.equity[1:], returns=result.returns, mid=bars.close),
        index=index,
    )
    fills = pd.DataFrame(
        result.fills,
        columns=["bar", "qty", "price", "position", "cost", "settlement", "completed"],
    )
    fills["time"] = [
        str(index[i]) if i < len(index) else str(bars.bar_end.iloc[-1]) for i in fills.bar
    ]
    return {
        "decisions.csv": decisions.to_csv(),
        "equity.csv": equity.to_csv(),
        "fills.csv": fills.to_csv(index=False),
    }


def simulate(bars, desired, fee, blocked=(), exact=False):
    opens, closes = bars.open.to_numpy(), bars.close.to_numpy()
    result = matrix_eval(opens, closes, desired, fee, unavailable=blocked)[0]
    if exact:
        reference = PaperExchange(fee).run(opens, closes, desired, blocked)
        compare(reference, result)
        return reference
    return result


def model_for(folder, table, bars, start, full):
    file = folder / "fold_plans" / f"{start}.json"
    if not file.exists():
        write(file, fit(table.iloc[:start], bars.iloc[:start], full))
    return read(file)


def score_block(table, start, model):
    # One context row for the previous forecast in X2.
    values = columns(table.iloc[start - 1 : start + BARS])
    return {k: v[1:] for k, v in scores(values, model).items()}


def matched_random(baseline, slots, seed):
    rng = np.random.default_rng(seed)
    random = np.zeros(len(baseline))
    for h in range(8, 20):
        mask = slots == h
        random[mask] = rng.permutation(baseline[mask])
    return random


def evaluate_block(reg, bars, signals, names, fold, start, full, seed, deadline):
    sub = bars.iloc[start : start + BARS]
    signals["random"] = matched_random(signals["N1"], sub.index.hour, seed + fold)
    paths, records = {}, []
    for name in names:
        check_time(deadline)
        values = signals[name]
        base = targets(name, values)
        base_info = dict(
            rule=name,
            fold=fold,
            start=start,
            stop=start + BARS,
            family=name[0] if name in RULES else "control",
            parent=RULES[name][1] if name in RULES else None,
            opportunities=int(np.count_nonzero(values)),
            params=dict(hold=horizon(name)),
        )
        for scenario, (fee, lag) in SCENARIOS.items():
            seeds = [seed + fold]
            if scenario == "outage" and full:
                seeds.extend([seed + fold + 100, seed + fold + 200])
            for j, fault_seed in enumerate(seeds):
                lost = outage(BARS, fault_seed) if scenario == "outage" else []
                desired = targets(name, values, lag=lag, lost=lost) if lag or len(lost) else base
                info = dict(
                    base_info,
                    scenario=scenario,
                    replicate=j,
                    fee_bp=fee,
                    lag=lag,
                    fault_seed=fault_seed,
                )
                rec, r = reg.evaluate(
                    info,
                    partial(
                        simulate,
                        sub,
                        desired,
                        fee,
                        lost,
                        exact=scenario == "base" and name in RULES,
                    ),
                )
                records.append(rec)
                if scenario == "base":
                    paths[name] = r
        if name in RULES:
            # One-dimensional expiry neighbourhood shared across folds.
            for shift in (-2, -1, 1, 2):
                hold = horizon(name) + shift
                if hold < 1:
                    continue
                alt = targets(name, values, hold=hold)
                info = dict(
                    base_info,
                    scenario="neighbour",
                    params=dict(hold=hold),
                    shift=shift,
                    replicate=0,
                )
                rec, _ = reg.evaluate(info, partial(simulate, sub, alt, 2.5))
                records.append(rec)
    return records, paths


def ranking(df, candidates):
    ranked = []
    for name in candidates:
        group = df[df.rule == name]
        core = group[group.scenario == "base"]
        if core.empty:
            continue
        scores_by_fold = core.sharpe.fillna(0)
        coverage = (core.trades >= 8).mean()
        deterministic = group[group.scenario.isin(["base", "double_fee", "lag_1h", "stress"])]
        robust = deterministic.capped.fillna(0).groupby(deterministic.fold).min().median()
        neighbours = group[group.scenario == "neighbour"].groupby("shift").sharpe.median().dropna()
        reasons = []
        if (scores_by_fold > 0).mean() <= 0.5 or scores_by_fold.median() <= 0:
            reasons.append("weak development Sharpe")
        if coverage < RESEARCH["coverage"]:
            reasons.append("trade coverage")
        if core.rejected.sum():
            reasons.append("execution refusals")
        if robust <= 0:
            reasons.append("cost/delay sensitivity")
        control = df[(df.rule == RULES[name][1]) & (df.scenario == "base")]
        if core.return_pct.mean() <= control.return_pct.mean():
            reasons.append("no gain over control")
        peak = max(neighbours.max() if len(neighbours) else 0, scores_by_fold.median())
        ranked.append(
            dict(
                rule=name,
                median=core.sharpe.median(),
                min_sr=core.sharpe.min(),
                recent=core.sharpe.iloc[-1],
                positive=(scores_by_fold > 0).mean(),
                min_trades=int(core.trades.min()),
                coverage=coverage,
                robust=robust,
                stress=group[group.scenario == "stress"].sharpe.median(),
                outage=group[group.scenario == "outage"].sharpe.median(),
                turnover=core.turnover.mean(),
                reasons=reasons,
                neighbours=neighbours.to_dict(),
                plateau=neighbours.median() / peak if peak > 0 else None,
                profitable_neighbours=(neighbours > 0).mean() if len(neighbours) else None,
            )
        )
    return sorted(
        ranked,
        key=lambda x: (
            bool(x["reasons"]),
            x["coverage"] < RESEARCH["coverage"],
            not np.isfinite(x["median"]) or x["median"] <= 0,
            -x["robust"],
            x["turnover"],
            x["rule"],
        ),
    )


def rolling_summary(bars, positions):
    # Independent restarts every 20 days on fixed out-of-fold target tapes.
    paths = []
    for i in range(0, len(positions) - BARS + 1, 240):
        target = positions[i : i + BARS].copy()
        target[0] = 0
        res = simulate(bars.iloc[i : i + BARS], target, 2.5)
        paths.append(summary(res))
    df = pd.DataFrame(paths)
    sr = df.sharpe.dropna()
    return dict(
        windows=len(df),
        mean=sr.mean(),
        median=sr.median(),
        min=sr.min(),
        p05=sr.quantile(0.05),
        positive=(df.sharpe > 0).mean(),
        worst_dd=df.drawdown_pct.max(),
        min_trades=df.trades.min(),
        below_eight=(df.trades < 8).mean(),
        fan=df.sharpe.tolist(),
    )


def remove_best(returns, holding):
    pnl = []
    for r, q in zip(returns.reshape(-1, BARS), holding.reshape(-1, BARS), strict=True):
        groups = np.flatnonzero((q != 0) & (np.r_[0, q[:-1]] == 0))
        if len(groups):
            pnl.extend((np.multiply.reduceat(1 + r, groups) - 1) * 10000)
    if len(pnl) <= 3:
        return {}
    trimmed = np.sort(pnl)[:-3]
    return dict(
        mean_account_bp=trimmed.mean(),
        trades=len(trimmed),
        se=trimmed.std(ddof=1) / np.sqrt(len(trimmed)) if len(trimmed) > 1 else None,
    )


def segments(returns, holding):
    ranges = {
        f"quarter{i + 1}": g for i, g in enumerate(np.array_split(np.arange(len(returns)), 4))
    }
    ranges.update(
        early=np.arange(max(0, len(returns) - BARS)),
        last170=np.arange(len(returns))[-BARS:],
        last340=np.arange(len(returns))[-2 * BARS :],
    )
    return {
        key: dict(
            sharpe=sharpe(returns[g]),
            exposure=np.mean(holding[g] != 0),
            mean_lots=np.mean(holding[g]),
            net_bp=(np.prod(1 + returns[g]) - 1) * 1e4,
        )
        for key, g in ranges.items()
        if len(g)
    }


def validate(history, folder, manifest, deadline):
    full = manifest["profile"] == "full"
    seed = manifest["seed"]
    rules = list(RULES) if full else RESEARCH["sprint"]
    names = rules + list(FULL_CONTROLS if full else SPRINT_CONTROLS)
    h = history.bars
    offsets = splits(len(h))
    table = build(history)
    reg = Registry(folder, manifest)
    records, choices, forward = [], [], []
    base_paths = {name: [] for name in names}
    holdings = {name: [] for name in rules}
    for fold, start in enumerate(offsets[:-1]):
        check_time(deadline)
        previous = ranking(pd.DataFrame(records), rules) if records else []
        chosen = next((r["rule"] for r in previous if not r["reasons"]), "flat")
        write(
            folder / "fold_plans" / f"choice-{fold}.json",
            dict(rule=chosen, train_end=start),
        )
        model = model_for(folder, table, h, start, full)
        block = score_block(table, start, model)
        block_rows, paths = evaluate_block(reg, h, block, names, fold, start, full, seed, deadline)
        for name in names:
            base_paths[name].append(paths[name])
        for name in rules:
            holdings[name].append(targets(name, block[name]))
        choices.append(chosen)
        forward.append(paths[chosen])
        records.extend(block_rows)
        print(
            f"Development {fold + 1}/{len(offsets) - 1} · preselected {chosen}",
            flush=True,
        )

    df = pd.DataFrame(records)
    write(folder / "stress.csv", df.to_csv(index=False))
    base = df[df.scenario == "base"].copy()
    write(folder / "folds.csv", base.to_csv(index=False))
    ranked = ranking(df, rules)
    paths = {k: np.concatenate(v) for k, v in base_paths.items()}
    panel = np.column_stack([paths[name] for name in rules])
    write(
        folder / "development_returns.csv",
        pd.DataFrame(paths, index=h.index[offsets[0] : offsets[-1]]).to_csv(),
    )
    if full:
        blends = compare_blends(history, table, paths, holdings, offsets, reg)
        write(folder / "portfolio.csv", pd.DataFrame(blends).to_csv(index=False))
    stats = analyse_panel(
        panel,
        paths["long"],
        full,
        seed,
        RESEARCH["full_draws" if full else "sprint_draws"],
        trial_count(history.root),
    )
    stats.update(
        order=rules,
        baseline="long",
        choices=choices,
        procedure_sr=sharpe(np.concatenate(forward)),
    )
    write(folder / "inference.json", stats)
    for row in ranked:
        name = row["rule"]
        j = rules.index(name)
        held = np.concatenate(holdings[name])
        row.update(
            stats["diagnostics"][j],
            by=stats["by"][j],
            segments=segments(paths[name], held),
            rolling=rolling_summary(h.iloc[offsets[0] : offsets[-1]], held),
            without_best=remove_best(paths[name], held),
            interval=stats["bootstrap"]["5"]["pointwise"][j],
        )
        row["advisory"] = {
            key: bool(row[key] >= RESEARCH[threshold])
            for key, threshold in (
                ("dsr", "dsr"),
                ("plateau", "plateau"),
                ("profitable_neighbours", "profitable"),
            )
            if row.get(key) is not None
        }
        if full:
            row["advisory"]["pbo"] = stats["overfit"]["pbo"] < RESEARCH["pbo"]
        row["vs_control_bp"] = np.mean(paths[name] - paths[RULES[name][1]]) * 10000
    ranked.sort(key=lambda r: bool(r["reasons"]))
    write(folder / "ranking.json", ranked)
    comparisons = []
    for row in ranked:
        name = row["rule"]
        parent = RULES[name][1]
        subset = df[(df.rule == name) & (df.scenario != "neighbour")]
        for item in subset.to_dict("records"):
            other = df[
                (df.rule == parent)
                & (df.fold == item["fold"])
                & (df.scenario == item["scenario"])
                & (df.replicate == item["replicate"])
            ].iloc[0]
            comparisons.append(
                dict(
                    rule=name,
                    control=parent,
                    fold=item["fold"],
                    scenario=item["scenario"],
                    replicate=item["replicate"],
                    eligible=item["opportunities"],
                    trades=item["trades"],
                    net_account_bp=item["return_pct"] * 100,
                    delta_bp=(item["return_pct"] - other.return_pct) * 100,
                    trade_factor=item["trade_factor"],
                    reason=", ".join(row["reasons"]) or "shortlist",
                    control_se_bp=np.std(paths[name] - paths[parent])
                    * 10000
                    / np.sqrt(len(paths[name])),
                )
            )
    write(
        folder / "strategy_comparisons.csv",
        pd.DataFrame(comparisons).to_csv(index=False),
    )

    check_time(deadline)
    start = offsets[-1]
    model = model_for(folder, table, h, start, full)
    selected = next((r["rule"] for r in ranked if not r["reasons"]), "flat")
    lock = dict(rule=selected, cutoff=start, model_hash=digest(model))
    if (folder / "selection.json").exists() and read(folder / "selection.json") != lock:
        raise ValueError("Locked selection has changed")
    write(folder / "selection.json", lock)
    sig = score_block(table, start, model)[selected]
    final = h.iloc[start:]
    desired = targets(selected, sig)
    reference = simulate(final, desired, 2.5, exact=True)
    final_stats = summary(reference)
    reg.evaluate(
        dict(
            rule=selected,
            params=dict(hold=horizon(selected)),
            fold="sealed",
            start=start,
            stop=len(h),
            scenario="base",
            family="reserved",
        ),
        lambda: reference,
    )
    for filename, csv in traces(final, sig, desired, reference).items():
        write(folder / filename, csv)
    accepted = bool(final_stats["sharpe"] > 0 and reference.trades >= 8 and not reference.rejected)
    plan = dict(
        challenge=manifest["challenge"],
        profile=manifest["profile"],
        data=manifest["data"],
        code=manifest["release"],
        config=manifest["config"],
        dependencies=manifest["dependencies"],
        rule=selected if accepted else "flat",
        evaluated=selected,
        model=model,
        train_end=start,
        warmup=len(h),
        last_bar=str(h.index[-1]),
        final=final_stats,
        reason="Passed the reserved check"
        if accepted
        else "No rule cleared the development checks"
        if selected == "flat"
        else "Reserved check failed",
        description=RULES[selected][2] if selected in RULES else "Stay flat",
        size_lots=1,
        hold=horizon(selected),
        expires="session end",
        seed=seed,
    )
    plan["id"] = digest(plan)
    write(folder / "plan.json", plan)
    return clean(plan)
