"""Post-selection diagnostics only. Neither the policy nor its approval consumes this output."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from harness.common import read

from .policy import RULE
from .research import CUT, OUT, candidates, data, features, results


def report():
    b, n = data(True)
    all_plans = candidates(features(b, n))
    names = [
        RULE,
        "stock",
        "inventory",
        "no_demand",
        "chain_no_revision",
        "demand_fade",
        "one_lot",
        "chain_direct",
        "squeeze",
        "all_news",
    ]
    rows, series = results(b, {name: all_plans[name] for name in names}, [CUT])
    rows.to_csv(OUT / "attribution.csv", index=False)
    assert abs(rows.net.iat[0] - read(OUT / "holdout.json")["round"]["net"]) < 0.01
    print(
        rows[rows.case == "base"][["rule", "net", "sr", "trades"]].round(2).to_string(index=False)
    )
    dev = pd.read_csv(OUT / "development.csv")
    daily = pd.read_csv(OUT / "holdout_daily.csv")
    theme = ["#106e68", "#7848a4", "#b85126"]
    panels = make_subplots(
        rows=3,
        cols=1,
        row_heights=[0.37, 0.31, 0.32],
        vertical_spacing=0.14,
        subplot_titles=[
            "Reserved 170 days  /  profit after costs, marked hourly",
            "Development  /  full-path hourly Sharpe by 170-day window",
            "What the morning news predicted  /  average daily move in basis points",
        ],
    )
    for key, label, col in zip(
        [RULE, "stock", "one_lot"],
        ["Frozen strategy", "Morning inventory alone", "Frozen signals capped at one lot"],
        theme,
        strict=True,
    ):
        eq = (np.cumprod(1 + series["base", key][0]) - 1) * 1e6
        panels.add_trace(
            go.Scatter(
                x=b.index[CUT:],
                y=eq,
                name=label,
                line=dict(color=col, width=2.4 if key == RULE else 1.4),
                hovertemplate="%{x}<br>%{y:$,.0f}<extra>" + label + "</extra>",
            ),
            row=1,
            col=1,
        )
    for key, label, col in zip(
        [RULE, "weekday", "squeeze"],
        ["Frozen strategy", "Weekday rule", "Energy and disruption"],
        theme,
        strict=True,
    ):
        g = dev[(dev.rule == key) & (dev.case == "base")]
        panels.add_trace(
            go.Bar(
                x=g.fold,
                y=g.sr,
                name=label,
                marker_color=col,
                legend="legend2",
                customdata=g.start,
                hovertemplate="%{customdata}<br>Sharpe %{y:.2f}<extra>" + label + "</extra>",
            ),
            row=2,
            col=1,
        )
    samples = []
    for df, label, col in [
        (pd.read_csv(OUT / "dev_daily.csv"), "Development", theme[0]),
        (daily, "Reserved", theme[1]),
    ]:
        g = df.groupby("lots").move_bp.agg(["mean", "size"])
        samples.append(g.assign(sample=label))
        panels.add_trace(
            go.Bar(
                x=g.index,
                y=g["mean"],
                text=["n=" + str(x) for x in g["size"]],
                textposition="outside",
                name=label,
                legend="legend3",
                marker_color=col,
                hovertemplate="Target %{x} lots<br>%{y:.1f} bp<extra>" + label + "</extra>",
            ),
            row=3,
            col=1,
        )
    pd.concat(samples).to_csv(OUT / "sizing.csv")
    panels.update_layout(
        height=1140,
        template="plotly_white",
        margin=dict(t=125, b=60, l=70, r=40),
        font=dict(family="Arial, sans-serif", color="#172e49"),
        title=dict(
            text="<b>Challenge 4</b>  /  Inventory, demand and the cost of acting", x=0.04, y=0.98
        ),
        legend=dict(orientation="h", x=0, y=1.065),
        legend2=dict(orientation="h", x=0, y=0.65),
        legend3=dict(orientation="h", x=0, y=0.29),
    )
    panels.update_yaxes(tickprefix="$", row=1, col=1)
    panels.update_yaxes(range=[-90, 155], row=3, col=1)
    panels.update_xaxes(dtick=1, row=3, col=1, title_text="Daily target in lots")
    panels.update_xaxes(dtick=1, row=2, col=1)
    panels.update_yaxes(zerolinecolor="#8697a4", gridcolor="#e4ebef")
    for a in panels.layout.annotations:
        a.update(x=0, xanchor="left", font_size=15)
    panels.write_html(
        OUT / "charts.html",
        include_plotlyjs=True,
        config={"displaylogo": False, "responsive": True},
    )


if __name__ == "__main__":
    report()
