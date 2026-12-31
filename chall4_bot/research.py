"""Offline C4 candidates, evaluated on complete qualifier-length windows."""

from pathlib import Path

import numpy as np
import pandas as pd

from harness.metrics import sharpe
from harness.sim import PaperExchange, compare, matrix_eval

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "practice_chall/muniquant_qualifier_history 4"
OUT = ROOT / "chall4_bot/results"
BLOCK = 2040
CUT = 16752
CASES = {"base": (2.5, 0), "double": (5, 0), "late": (2.5, 1), "stress": (5, 1)}


def data(final=False):
    end = CUT + BLOCK * int(final)
    b = pd.read_csv(
        P / "prices_hourly.csv",
        nrows=end,
        index_col="timestamp",
        parse_dates=["timestamp", "bar_end"],
    )
    n = pd.read_csv(P / "news.csv", parse_dates=["tradable_from_bar", "timestamp"])
    n = n[n.tradable_from_bar <= b.index[-1]].copy()
    assert b.index.equals(
        pd.DatetimeIndex(
            [
                day + pd.Timedelta(hours=i)
                for day in pd.bdate_range("2020-12-18", periods=end // 12)
                for i in range(8, 20)
            ]
        )
    )
    assert (n.timestamp < n.tradable_from_bar).all() and n.tradable_from_bar.isin(b.index).all()
    assert n.news_id.is_unique and not n.isna().any().any()
    assert not b.isna().any().any() and (b.open.values[1:] == b.close.values[:-1]).all()
    daily = pd.read_csv(P / "prices_daily.csv", nrows=end // 12)
    for col, op in zip(
        ("open", "high", "low", "close", "volume_lots"),
        ("first", "max", "min", "last", "sum"),
        strict=True,
    ):
        np.testing.assert_array_equal(daily[col], b.groupby(b.index.date)[col].agg(op))
    return b, n


def features(b, n):
    days = b.index[::12]
    o = n[n.tradable_from_bar.dt.hour == 8].copy()
    o["s"] = np.where(o.sentiment == "positive", 1, -1)
    o["v"] = o.s * o.strength
    o["k"] = o.category.str[:4] + "_" + o.window.str[:3]

    def flag(k, s):
        return days.isin(o.loc[(o.k == k) & (o.s == s), "tradable_from_bar"]).astype(int)

    def signed(field):
        return o.pivot_table(
            index="tradable_from_bar", columns="k", values=field, aggfunc="sum", fill_value=0
        ).reindex(days, fill_value=0)

    a = signed("s")
    w = signed("v")
    tab = pd.DataFrame(index=days)
    tab["stock"] = 2 * flag("INVE_pre", -1) - 1
    tab["revision"] = flag("INVE_aft", 1)
    tab["evening"] = np.sign(a.INVE_aft)
    tab["supply"] = 1 - 2 * flag("SUPP_pre", 1)
    tab["energy"] = 1 - 2 * flag("ENER_aft", 1)
    tab["usage"] = np.sign(a.PHYS_pre)
    tab["demand"] = np.sign(a.PHYS_pre + a.PHYS_aft)
    tab["trade"] = np.sign(a.TRAD_aft)
    tab["macro"] = np.sign(a.MACR_pre + a.MACR_aft)
    tab["analyst"] = np.sign(a.ANAL_aft)
    tab["squeeze"] = np.sign(a.ENER_pre - a.SUPP_aft)
    tab["stocks_net"] = np.sign(-a.INVE_pre)
    tab["all_news"] = np.sign(w.sum(axis=1))
    tab["prior"] = np.sign(b.open.iloc[::12].diff()).fillna(0)
    tab["weekday"] = np.select(
        [days.dayofweek == 3, days.dayofweek == 4],
        [1 - 2 * flag("SUPP_aft", 1), 2 * flag("ENER_pre", 1) - 1],
        default=0,
    )
    ret = (b.close.to_numpy()[11::12] / b.open.to_numpy()[::12] - 1) * 1e4
    perf = (tab.weekday * ret - 5 * tab.weekday.abs()).shift().rolling(120)
    tab["calendar"] = tab.weekday * (np.sqrt(120) * perf.mean() > 3 * perf.std())
    prev = n[(n.window == "intraday") & (n.sentiment == "positive") & (n.category == "INVENTORIES")]
    tab["warning"] = np.r_[False, days.normalize().isin(prev.tradable_from_bar.dt.normalize())[:-1]]
    tab["available"] = days.isin(o.tradable_from_bar)
    tab["triangle"] = a.ENER_pre - a.SUPP_aft + a.INVE_aft
    tab["tight"] = tab.triangle - a.INVE_pre
    tab["triangle_full2"] = 2 * tab.triangle - a.INVE_pre - a.SUPP_pre
    for topic in ["ENERGY_COSTS", "SUPPLY_DISRUPTION"]:
        events = n[(n.window == "intraday") & (n.sentiment == "negative") & (n.category == topic)]
        tab[topic] = np.r_[
            False, days.normalize().isin(events.tradable_from_bar.dt.normalize())[:-1]
        ]
    return tab.astype(int)


def candidates(t):
    v = t.stock
    j = t.revision
    base = v + j
    pair = v + t.evening
    plans = dict(
        flat=v * 0,
        passive=v * 0 + 1,
        all_news=t.all_news,
        price=t.prior,
        weekday=t.weekday,
        calendar=t.calendar,
        old_macro=np.sign(t.macro + t.trade),
        stocks_net=t.stocks_net,
        stock=v,
        reversal=j,
        evening=t.evening,
        inventory=base,
        override=np.sign(v + 2 * j),
        double=v + 2 * j,
        split=pair,
        inventory_full=pair + j,
        usage=-t.usage,
        demand=-t.demand,
        demand_direct=base + t.demand,
        demand_fade=base - t.demand,
        usage_fade=base - t.usage,
        demand_confirm=v * (v * t.demand == 1),
        demand_contra=v * (v * t.demand == -1),
        supply=t.supply,
        energy=t.energy,
        squeeze=t["squeeze"],
        tightness=base + t.supply,
        energy_link=base + t.energy,
        scarcity=base + t["squeeze"],
        tight_confirm=v * (v == t.supply),
        tight_short=base * (~((v < 0) & (t.supply > 0))),
        tight_long=base * (~((v > 0) & (t.supply < 0))),
        trade=base + t.trade,
        analyst=base - t.analyst,
        calendar_stock=base + t.calendar,
        calendar_only_stock=np.where(t.calendar != 0, t.calendar, base),
        physical_supply=base - t.demand + t.supply,
        pressure=base - t.demand + t.trade,
    )

    def veto(q):
        return np.where(t.warning, np.minimum(q, 0), q) * t.available

    w = -t.demand
    u = -t.usage
    prev = t.warning
    linked = base + w
    q = veto(linked)
    plans.update(
        ag_triangle=np.sign(t.triangle),
        ag_tight=np.sign(t.tight),
        ag_full=np.sign(t.triangle_full2),
        ag_plus_stock=base + np.sign(t.tight),
        ag_plus_chain=q + np.sign(t.tight),
        demand_veto=base * (v * w >= 0),
        usage_veto=base * (v * u >= 0),
        demand_boost=np.where(v * w > 0, 2 * v, base),
        usage_boost=np.where(v * u > 0, 2 * v, base),
        demand_without_revision=v + w,
        usage_without_revision=v + u,
        demand_heavy=v + 2 * j + w,
        demand_analyst=linked - t.analyst,
        demand_energy=linked + t["squeeze"],
        prior=base - prev,
        prior_demand=linked - prev,
        prior_calendar=linked - prev + t.calendar,
        usage_calendar=base + u + t.calendar,
        demand_calendar=linked + t.calendar,
        calendar_scarcity=base + t["squeeze"] + t.calendar,
        prior_one=np.sign(linked - prev),
        prior_short=np.sign(base - prev),
        prior_noflip=np.where((linked - prev) * v >= 0, linked - prev, 0),
        prior_noflip1=np.where((linked - prev) * v >= 0, np.sign(linked - prev), 0),
        prior_usage=base + u - prev,
        prior_heavy=v + 2 * j + w - prev,
        prior_trade=linked - prev + t.trade,
        prior_morning=v - prev,
        inventory_chain=q,
        one_lot=np.sign(q),
        no_demand=veto(base),
        veto_stock=veto(v),
        pre_only=veto(base + u),
        pre_one=np.sign(veto(base + u)),
        pre_one_noevening=np.sign(veto(v + u)),
        chain_trade=veto(linked + t.trade),
        chain_no_revision=veto(v + w),
        single_inventory=np.sign(veto(base)),
        chain_veto=veto(base * (v * w >= 0)),
        chain_supply=veto(linked + t.SUPPLY_DISRUPTION),
        chain_energy=veto(linked + t.ENERGY_COSTS),
        chain_both=veto(linked + t.SUPPLY_DISRUPTION + t.ENERGY_COSTS),
        chain_heavy=veto(v + 2 * j + w),
        skip_morning=np.where((prev == 1) & (v > 0), 0, linked),
        chain_direct=veto(base + t.demand),
        chain_no_morning=veto(j + w),
    )
    return {k: np.repeat(np.clip(np.asarray(q, dtype=int), -2, 2), 12) for k, q in plans.items()}


def results(b, plans, starts):
    rows = []
    series = {}
    for i, start in enumerate(starts):
        bars = b.iloc[start : start + BLOCK]
        op, cl = bars.open.to_numpy(), bars.close.to_numpy()
        q = np.stack([z[start : start + BLOCK] for z in plans.values()])
        q[:, 0] = 0
        for case, (fee, lag) in CASES.items():
            pos = np.roll(q, lag, axis=1)
            pos[:, 0] = 0
            for k, path in zip(plans, matrix_eval(op, cl, pos, fee), strict=True):
                if len(plans) == 1:
                    compare(path, PaperExchange(fee).run(op, cl, pos[0]))
                series.setdefault((case, k), []).append(path.returns)
                rows.append(
                    dict(
                        rule=k,
                        case=case,
                        fold=i + 1,
                        start=str(bars.index[0].date()),
                        net=path.equity[-1] - 1e6,
                        sr=sharpe(path.returns),
                        trades=path.trades,
                        dd=100 * max(1 - path.equity / np.maximum.accumulate(path.equity)),
                        cost=path.fees,
                    )
                )
    return pd.DataFrame(rows), series


def develop():
    b, n = data()
    t = features(b, n)
    plans = candidates(t)
    rows, series = results(b, plans, range(CUT - 8 * BLOCK, CUT, BLOCK))
    stats = []
    for k in plans:
        z = rows[rows.rule == k]

        def pooled(case, m=8, k=k):
            return sharpe(np.concatenate(series[case, k][-m:]))

        base = z[z.case == "base"]
        stats.append(
            dict(
                rule=k,
                sr=pooled("base"),
                recent=pooled("base", 2),
                stress=pooled("stress"),
                recent_stress=pooled("stress", 2),
                positive=(base.net > 0).sum(),
                stress_wins=(z[z.case == "stress"].net > 0).sum(),
                worst=base.sr.min(),
                trades_min=base.trades.min(),
                net=base.net.sum(),
            )
        )
    score = pd.DataFrame(stats).set_index("rule")
    rows.to_csv(OUT / "development.csv", index=False)
    score.to_csv(OUT / "comparison.csv")
    print(score.drop(columns=["net"]).round(2).to_string())
    return b, n, t, plans, rows, series


if __name__ == "__main__":
    develop()
