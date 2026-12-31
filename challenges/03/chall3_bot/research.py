"""Only the explicit sealed test may score the last 170 trading days."""

import numpy as np
import pandas as pd

from harness.common import BARS, ROOT
from harness.data import load
from harness.metrics import sharpe, summary
from harness.sim import PaperExchange, compare, matrix_eval

SOURCE = ROOT / "practice_chall" / "muniquant_qualifier_history 3"
OUT = ROOT / "chall3_bot" / "results"
CHALLENGE = "2026-12-18"
START = 206
BLOCK = 170
COUNT = 7
END = START + BLOCK * COUNT


def source(sealed=False):
    history = load(SOURCE)
    if len(history.bars) != (END + BLOCK) * 12 or not history.audit["client_matches"]:
        raise ValueError("Unexpected challenge input")
    return history if sealed else history.prefix(END * 12)


def frame(h):
    b = h.bars
    idx = b.index[::12]
    df = h.news[h.news.tradable_from_bar.dt.hour == 8].copy()
    df["s"] = df.sentiment.map({"positive": 1, "negative": -1})
    df["code"] = df.category.str[:3] + df.window.str[0] + df.sentiment.str[0]
    count = (
        df.pivot_table(index="tradable_from_bar", columns="code", aggfunc="size")
        .reindex(idx)
        .fillna(0)
    )
    s = (
        df.pivot_table(index="tradable_from_bar", columns="category", values="s", aggfunc="sum")
        .reindex(idx)
        .fillna(0)
    )
    m = s.MACRO
    t = s.TRADE_POLICY
    pair = np.sign(m) * (m * t > 0)
    out = pd.DataFrame(
        dict(
            m=np.sign(m),
            t=np.sign(t),
            pair=pair,
            single=np.sign(m + t) * ((m == 0) | (t == 0)),
            any=np.sign(m + t),
            conflict=np.sign(m) * (m * t < 0),
            all_news=np.sign(s.sum(axis=1)),
        ),
        index=idx,
    )
    out["weekday"] = np.where(
        idx.dayofweek == 1,
        np.where(count.PROap > 0, -1, 1),
        np.where(idx.dayofweek == 2, np.where(count.GEOpn > 0, 1, -1), 0),
    )
    out["day_bp"] = (b.close.to_numpy()[11::12] / b.open.to_numpy()[::12] - 1) * 1e4
    out["pm_bp"] = (b.close.to_numpy()[11::12] / b.open.to_numpy()[6::12] - 1) * 1e4
    out["risk"] = (b.close / b.open - 1).rolling(120).std().shift().iloc[::12] * 1e4
    out["am_bp"] = (b.open.to_numpy()[6::12] / b.open.to_numpy()[::12] - 1) * 1e4
    return out


def hold(signal, entry=6, exit=12):
    a = np.zeros((len(signal), 12), int)
    a[:, entry:exit] = np.asarray(signal, dtype=int)[:, None]
    return a.ravel()


def candidates(h, d):
    plans = {key: hold(d[key]) for key in ["m", "t", "single", "conflict", "any", "all_news"]}
    plans["passive"] = np.ones(len(d) * 12, int)
    plans["weekday"] = hold(d.weekday, 0)
    plans["morning_momentum"] = hold(np.sign(d.am_bp))
    for hour in [0, 1, 3, 4, 5, 6, 7, 8]:
        plans[f"pair_{8 + hour}"] = hold(d.pair, hour)
    plans["staged"] = hold(d.pair, 1) + hold(d.pair, 6)
    plans["pair_14_cut"] = hold(d.pair, 6, 11)
    plans["pair_confirm"] = hold(d.pair * (d.pair * d.am_bp >= 0))
    plans["pair_calm"] = hold(d.pair * (d.pair * d.am_bp >= -d.risk * np.sqrt(12) * 0.5))
    plans["pair_inverse_risk"] = hold(d.pair * np.clip(np.floor(80 / d.risk + 0.5), 1, 3).fillna(1))
    price = h.bars.open.iloc[::12]
    for horizon in (3, 10, 60, 120):
        gap = (price / price.rolling(horizon + 1).mean() - 1) * 1e4
        z = gap / (d.risk * np.sqrt(12 * horizon / 3))
        for threshold in (0, 1, 1.5):
            q = (-np.sign(z) * (abs(z) > threshold)).fillna(0)
            plans[f"revert_{horizon}_{threshold}"] = hold(q, 0)
    plans["revert_mix"] = np.sign(plans["revert_3_1"] + plans["revert_120_1"])
    plans["pair_revert"] = plans["revert_mix"] + 2 * plans["pair_14"]
    for base in ["revert_mix", "revert_3_1", "revert_3_1.5", "revert_60_1"]:
        for weight in [1, 2]:
            plans[f"mix_{base}_{weight}"] = plans["staged"] * weight + plans[base]
    plans["mix_pm"] = plans["pair_14"] * 3 + plans["revert_mix"]
    return plans


def run(b, orders, fee=2.5, delay=0, blocked=()):
    q = np.array(orders, int).copy()
    q[0] = 0
    if delay:
        q = np.r_[np.zeros(delay, int), q[:-delay]]
    a = b.open.to_numpy()
    c = b.close.to_numpy()
    path = PaperExchange(fee).run(a, c, q, blocked)
    compare(path, matrix_eval(a, c, q, fee, unavailable=blocked)[0])
    if path.rejected or len(path.returns) != BARS:
        raise ValueError("Execution limits or clock mismatch")
    return path


def gains(path):
    """Split crossing fills into exit and new entry, including settlement."""
    balance = 0
    pos = 0
    result = []
    for f in path.fills:
        qty = f["qty"]
        price = f["price"]
        if pos * qty < 0 and abs(qty) >= abs(pos):
            result.append(balance + pos * price * 25)
            qty += pos
            pos = 0
            balance = 0
        pos += qty
        balance -= qty * price * 25
    assert pos == 0 and len(result) == path.trades
    np.testing.assert_allclose(sum(result), path.equity[-1] - path.equity[0], atol=1e-6)
    return np.array(result)


SCENARIOS = {"base": (2.5, 0), "fees": (5, 0), "delay": (2.5, 1), "stress": (5, 1)}


def evaluate(b, plans, blocks):
    rows = []
    returns = {}
    for k in blocks:
        i = (START + k * BLOCK) * 12
        section = slice(i, i + BARS)
        for name, q in plans.items():
            for scenario, (fee, delay) in SCENARIOS.items():
                res = run(b.iloc[section], q[section], fee, delay)
                pnl = gains(res)
                rows.append(
                    dict(
                        fold=k + 1,
                        rule=name,
                        scenario=scenario,
                        **summary(res),
                        wins=(pnl > 0).sum(),
                        hit_rate=(pnl > 0).mean() if len(pnl) else None,
                        pnl=pnl.sum(),
                        without_best3=np.sort(pnl)[:-3].sum(),
                    )
                )
                returns.setdefault((name, scenario), []).append(res.returns)
    frame = pd.DataFrame(rows)
    summary_rows = []
    for (name, scenario), x in frame.groupby(["rule", "scenario"]):
        r = np.concatenate(returns[name, scenario])
        summary_rows.append(
            dict(
                rule=name,
                scenario=scenario,
                sr=sharpe(r),
                median=x.sharpe.median(),
                worst=x.sharpe.min(),
                positive=(x.pnl > 0).sum(),
                min_trades=x.trades.min(),
                trades=x.trades.sum(),
                hit=x.wins.sum() / max(1, x.trades.sum()),
                mean_pct=x.return_pct.mean(),
                sum_pnl=x.pnl.sum(),
                worst_dd_pct=x.drawdown_pct.max(),
                last2=sharpe(r[-2 * BARS :]),
            )
        )
    return frame, pd.DataFrame(summary_rows), returns


def development():
    OUT.mkdir(exist_ok=True)
    h = source()
    d = frame(h)
    d.to_csv(OUT / "development_days.csv")
    plans = candidates(h, d)
    rows, stats, paths = evaluate(h.bars, plans, range(COUNT))
    rows.to_csv(OUT / "development_folds.csv", index=False)
    stats.to_csv(OUT / "development_summary.csv", index=False)
    names = list(plans)
    np.savez_compressed(
        OUT / "development_paths.npz",
        **{name: np.concatenate(paths[name, "base"]) for name in names},
    )
    show = stats[stats.scenario == "base"].set_index("rule")
    show["stress"] = stats[stats.scenario == "stress"].set_index("rule").sr
    print(
        show[["sr", "median", "worst", "positive", "min_trades", "hit", "last2", "stress"]]
        .sort_values("sr", ascending=False)
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    development()
