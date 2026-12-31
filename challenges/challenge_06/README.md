[All challenges](../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 06 · Delayed trade-policy reaction

[Daily bot](my_bot.py) · [Second revision](my_bot_v2.py) · [Daily replay](backtest.py) · [v2 checks](research/verify_v2.py)

**[Team result](../../README.md#recorded-simulator-results) · 2026-12-21** · +3.17% return · Sharpe 2.21 · 82 completed trades

The team summary does not distinguish between the daily rule and the v2 extension.

## Strategy

Tag a negative after-close TRADE_POLICY headline of strength at least 0.60 on Monday, Tuesday or Wednesday. Trade it two trading days later. For the daily strategy Monday and Tuesday stay flat.

* Wednesday targets −3 lots on a hit and +2 on confirmed absence.
* Thursday and Friday short on a hit. The prior daily return sets the magnitude to 3, 2, 1 or 0 as it crosses −0.5%, +0.5% and +1.5%.
* Without a hit, require a positive two-day return to buy two lots Thursday or one Friday. Missing source coverage suppresses absence trades.

At the close, replace the target with the next day's. The second revision adds one lot in the direction of the last six bars after positive intraday MACRO if the absolute move reaches one volatility estimate scaled by √6. It lasts up to six bars, expires overnight, cannot oppose the core and respects limits of −3 and +2.

## Evidence and limits

The daily rule returned +10.03% over the last 170 historical days, +9.63% at double fees and +8.59% with a one-bar delay. The median across 228 overlapping windows was +4.64%. The daily rule and the v2 extension have separate runners. The original backtest uses the daily rule. Compare v2 separately for timing risk and incremental exposure. Monday-starting 170-day samples overlap heavily, so the number of starts exaggerates the amount of independent evidence.

## Offline review

Place the three local CSVs beside this README. Run from the repository root with the virtual environment activated.

```sh
cd challenges/challenge_06
python backtest.py
```
