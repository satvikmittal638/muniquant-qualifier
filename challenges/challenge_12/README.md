[All challenges](../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 12 · Supply, analyst timing and production

[Bot](my_bot.py) · [Replay](backtest.py) · [Strength audit](strength_audit.py) · [Placebo tests](placebo.py) · [Residual checks](verify_residuals.py)

**[Team result](../../README.md#recorded-simulator-results) · 2026-12-27** · +3.24% return · Sharpe 4.01 · 86 completed trades

## Strategy

Tuesday’s forecast adds +30 bp if positive pre-open SUPPLY_DISRUPTION is present and −120 bp otherwise. Wednesday starts with the production forecast alone. From 09:00, a negative intraday ANALYST_RESEARCH story that has yet to arrive becomes progressively less likely. The bot can buy up to two lots while waiting. On arrival it applies a negative adjustment over the remaining bars, with an additional −40 bp in the final hour.

For production, encode a missing negative pre-open item as −0.30 and a present one as 0.20 plus strength. Regress completed daily moves after subtracting the weekday effect on this factor. The live settings use 250 days at most, 60 days of warm-up and a 60-day half-life. Size near one lot per 23 bp of forecast after the relevant cost allowance, reduce for recent variance and clamp to ±5. A large reversal may require two clips.

## Evidence and limits

The production relationship changed sign late in the history. The fitted coefficient can adapt, but it will lag an abrupt change. The full-history replay of the live settings returned +45.87% with one clip per bar and +46.62% with two. These fills are assumptions. The original 120-day half-life scenario is a comparator.

## Offline review

Place the three local CSVs beside this README. Run from the repository root with the virtual environment activated.

```sh
cd challenges/challenge_12
python -m unittest test_bot
python backtest.py
```
