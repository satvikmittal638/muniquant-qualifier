"""Independent fill check, round trips and aligned comparison for the C5 extension."""

import numpy as np
import pandas as pd

from harness.metrics import sharpe, summary
from harness.sim import PaperExchange

from .audit import OUT
from .paths import fast, inputs
from .priority import NAME
from .search import STARTS, candidates, context


def ledger(sim):
    # Same-side target changes belong to the same round trip. Split reversals at the fill.
    pos = 0
    trades = []
    trade = {}
    for fill in sim.fills:
        qty = fill["qty"]
        price = fill["price"]
        if pos and qty * pos < 0 and abs(qty) >= abs(pos):
            trade["net"] += pos * 25 * price
            trade["end"] = fill["bar"]
            trades.append(trade)
            qty += pos
            pos = 0
        if qty:
            if pos == 0:
                trade = dict(start=fill["bar"], side=int(np.sign(qty)), net=0.0)
            pos += qty
            trade["net"] -= 25 * qty * price
    assert not pos and len(trades) == sim.trades
    np.testing.assert_allclose(sum(t["net"] for t in trades), sim.equity[-1] - 1e6, atol=1e-6)
    return pd.DataFrame(trades)


def main():
    x = inputs()
    ctx = context(x)
    rows = []
    alltrades = []
    graphs = []
    ablation = []
    rules = ["inventory", "mh", "fade", "blend_liquid", "inv_fade", "prefer_mh", NAME]
    for j in STARTS:
        s = j * 12
        e = s + 2040
        variants = candidates(ctx, s, e)
        for k in rules:
            q = variants[k]
            sim = PaperExchange().run(x.price[s:e], x.b.close.values[s:e], q)
            assert sim.rejected == 0
            np.testing.assert_array_equal(sim.positions, q)
            np.testing.assert_allclose(sim.returns, fast(x, s, q)[0], atol=1e-12)
            tr = ledger(sim)
            tr["first"] = x.b.index[s + tr.start]
            tr["last"] = x.b.index[s + tr.end - 1]
            tr["rule"] = k
            tr["day"] = j
            alltrades.append(tr)
            stats = summary(sim)
            rows.append(
                dict(
                    name=k,
                    day=j,
                    net=sim.equity[-1] - 1e6,
                    hit_pct=100 * tr.net.gt(0).mean(),
                    ex_top3=sim.equity[-1] - 1e6 - tr.net.nlargest(3).sum(),
                    max_exposure_pct=np.max(abs(q) * 25 * x.price[s:e] / sim.equity[:-1]) * 100,
                    **stats,
                )
            )
            graphs.append(
                pd.DataFrame(
                    dict(
                        timestamp=x.b.index[s:e],
                        day=j,
                        rule=k,
                        lots=q,
                        r=sim.returns,
                        pnl=np.diff(sim.equity),
                    )
                )
            )
        # Attribution by removals. Recompute fees and all other decisions each time.
        fade = variants["fade"]
        inv = variants["inventory"]
        quiet = variants["quiet50"]
        for omit, q in [
            ("none", variants[NAME]),
            ("inventory", np.where(fade != 0, fade, quiet)),
            ("fade", np.where(inv != 0, 4 * inv, quiet)),
            ("headlines", variants["inv_fade"]),
            ("volatility_filter", variants["prefer_mh"]),
        ]:
            r, done, pnl, _ = fast(x, s, q)
            ablation.append(
                dict(day=j, removed=omit, sharpe=sharpe(r), trades=done.sum(), net=pnl.sum())
            )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "trials.csv", index=False)
    pd.concat(alltrades).to_csv(OUT / "trade_ledger.csv", index=False)
    pd.DataFrame(ablation).to_csv(OUT / "ablation.csv", index=False)
    g = pd.concat(graphs)
    g.to_csv(OUT / "hourly.csv.gz", index=False, compression="gzip")
    print(
        d[d.name == NAME][
            [
                "day",
                "net",
                "sharpe",
                "return_pct",
                "trades",
                "fees",
                "hit_pct",
                "ex_top3",
                "drawdown_pct",
                "max_exposure_pct",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(pd.DataFrame(ablation).pivot(index="removed", columns="day", values="sharpe").round(3))
    print(g.groupby("rule").r.aggregate(sharpe).round(3))


if __name__ == "__main__":
    main()
