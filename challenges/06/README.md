[All challenges](../../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 06 · Delayed trade-policy reaction

[Daily bot](../../practice_chall/muniquant_qualifier_history%206/my_bot.py) · [Second revision](../../practice_chall/muniquant_qualifier_history%206/my_bot_v2.py) · [Daily replay](../../practice_chall/muniquant_qualifier_history%206/backtest.py) · [v2 checks](../../practice_chall/muniquant_qualifier_history%206/research6/verify_v2.py)

## Strategy

Tag a negative after-close TRADE_POLICY headline of strength at least 0.60 on Monday, Tuesday or Wednesday. Trade it two trading days later. For the daily strategy Monday and Tuesday stay flat.

* Wednesday targets −3 lots on a hit and +2 on confirmed absence.
* Thursday and Friday short on a hit. The prior daily return sets the magnitude to 3, 2, 1 or 0 as it crosses −0.5%, +0.5% and +1.5%.
* Without a hit, require a positive two-day return to buy two lots Thursday or one Friday. Missing source coverage suppresses absence trades.

At the close, replace the target with the next day's. The second revision adds one lot in the direction of the last six bars after positive intraday MACRO if the absolute move reaches one volatility estimate scaled by √6. It lasts up to six bars, expires overnight, cannot oppose the core and respects limits of −3 and +2.

## Evidence and limits

The daily rule returned +10.03% over the last 170 historical days, +9.63% at double fees and +8.59% with a one-bar delay. The median across 228 overlapping windows was +4.64%. The daily rule and the v2 extension have separate runners. The original backtest uses the daily rule. Compare v2 separately for timing risk and incremental exposure. Monday-starting 170-day samples overlap heavily, so the number of starts exaggerates the amount of independent evidence.

## Offline review

Use the [round directory](../../practice_chall/muniquant_qualifier_history%206) for the three local CSVs. Run from the repository root with the virtual environment activated.

```sh
cd "practice_chall/muniquant_qualifier_history 6"
python backtest.py
```
