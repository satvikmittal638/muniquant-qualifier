"""Offline, self-contained interactive plots for the completed qualifier."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent


def build():
    days = pd.read_csv(HERE / "days.csv")
    trades = pd.read_csv(HERE / "round_trips.csv")
    folds = pd.read_csv(HERE / "folds.csv")
    base = folds.loc[folds.scenario == "base"].pivot(index="fold", columns="rule", values="pnl")
    ink, green, orange = "#163252", "#097768", "#bf4c24"
    fig = make_subplots(
        rows=3,
        cols=1,
        vertical_spacing=0.124,
        row_heights=[0.4, 0.32, 0.28],
        subplot_titles=(
            "Cumulative net profit by game date",
            "Realized profit by completed trade and opening signal",
            "Modeled contribution of standalone rare entries, including size increases",
        ),
    )
    for col, label, color, dash in [
        ("ideal", "Chosen rule · modeled", "#8960ac", "dot"),
        ("no_standalone_rare", "Block rare-only entries · modeled", green, "solid"),
        ("actual", "Actual fills", ink, "solid"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=days.date,
                y=days[col].cumsum(),
                name=label,
                line=dict(color=color, dash=dash, width=2.4),
                hovertemplate=label + "<br>%{x|%d %b %Y} · %{y:$,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
    for signal, label, color in [
        ("agreement", "Both agree", green),
        ("single", "One core vote", ink),
        ("rare_only", "Rare only", orange),
    ]:
        t = trades.loc[trades.opening_signal == signal]
        fig.add_trace(
            go.Bar(
                x=t.number,
                y=t.pnl,
                name=label,
                marker_color=color,
                legend="legend2",
                customdata=t[["first_held_bar", "side", "peak_lots"]],
                hovertemplate=label
                + " · #%{x} · %{y:$,.2f}<br>%{customdata[0]}<br>%{customdata[1]} · peak %{customdata[2]} lots<extra></extra>",
            ),
            row=2,
            col=1,
        )
    delta = base.selected - base.no_standalone_rare
    starts = folds.loc[(folds.rule == "selected") & (folds.scenario == "base"), "start"]
    fig.add_trace(
        go.Bar(
            x=["History " + str(i) for i in range(1, 9)] + ["This round"],
            y=delta,
            marker_color=[green if n > 0 else orange for n in delta],
            showlegend=False,
            texttemplate="%{y:$,.0f}",
            textposition="outside",
            customdata=starts,
            hovertemplate="%{x} · starts %{customdata}<br>With minus without · %{y:$,.2f}<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.update_layout(
        height=1140,
        template="plotly_white",
        font=dict(family="Arial, sans-serif", color=ink),
        margin=dict(l=76, r=32, t=114, b=48),
        barmode="overlay",
        legend=dict(orientation="h", y=1.05, x=0),
        legend2=dict(orientation="h", y=0.64, x=0),
        title=dict(text="<b>Dec18-News</b>  /  Challenge 3 review", x=0.04, y=0.98),
    )
    for annotation in fig.layout.annotations:
        annotation.update(x=0, xanchor="left", font_size=15)
    fig.update_yaxes(
        tickprefix="$", separatethousands=True, gridcolor="#e2e9ee", zerolinecolor="#98a9bb"
    )
    fig.update_yaxes(range=[delta.min() * 1.25, delta.max() * 1.4], row=3, col=1)
    fig.update_xaxes(showgrid=False)
    fig.update_xaxes(dtick=2, row=2, col=1)
    fig.write_html(
        HERE / "charts.html",
        include_plotlyjs=True,
        config={"displaylogo": False, "responsive": True},
    )


if __name__ == "__main__":
    build()
