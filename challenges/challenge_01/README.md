[All challenges](../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 01 · Practice harness

[Rule catalog](../../harness/strategies/__init__.py) · [Signal calculation](../../harness/strategy.py) · [Portfolio](../../harness/portfolio.py) · [Validation](../../harness/validate.py) · [Parameters](../../harness/qualifier.toml)

**[Team result](../../README.md#recorded-simulator-results) · Practice (unscored)** · +5.70% return · Sharpe 2.09 · 79 completed trades

The practice result is excluded from the scored totals.

## Strategy

The unnumbered download is the practice market. The harness uses it to compare candidate rules with simple controls. The default short search evaluates four independent signals.

| Rule | Decision | Initial holding period |
|---|---|---|
| N1 | Follow the common direction of after-close and pre-open sentiment at 08:00 when the signs agree. | 3 bars |
| C1 | Trade the opening move’s direction at 19:00. | 1 bar |
| P1 | Take the failed-breakout signal derived from the completed price path. | 3 bars |
| X1 | Follow a large intraday move when its news agrees. Fade a large move with no news. | 3 bars |

The shock threshold is calibrated by hour on training observations. The default sizing configuration limits each target to one lot. A flat decision is available when selection gates fail.

## Evidence and limits

The full search adds delayed headlines, calendar effects, trend pullbacks and downside filters. The controls include no trade, simple sentiment, continuation and reversal. The selection process uses purging, resampling and cost checks.

## Offline review

Place the three local CSVs beside this README. Run from the repository root with the virtual environment activated.

```sh
python -m pytest -q tests/test_core.py
```
