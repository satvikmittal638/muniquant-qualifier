[All challenges](../../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 09 · Friday demand and delayed reversals

[Bot](../../practice_chall/muniquant_qualifier_history%209/my_bot.py) · [Replay](../../practice_chall/muniquant_qualifier_history%209/backtest.py) · [Friday stress test](../../practice_chall/muniquant_qualifier_history%209/friday_stress.py) · [Blend comparison](../../practice_chall/muniquant_qualifier_history%209/blend_check.py)

## Strategy

At Thursday’s closing tick, target −1 for Friday if any negative after-close PHYSICAL_DEMAND item is present. Otherwise target +4 on a confirmed opening release. If the release is missing, avoid the long. Hold through Friday and recompute for Monday.

On other days, average two forecasts. One combines demand conditional on the direction three days ago, delayed price reversal, repeated energy news and inverted supply counts. The other fades the daily return three sessions ago and a 24-bar move ending 30 bars ago, clips the sum to ±1 and adds one for at least two net negative ENERGY_COSTS items. Clip again, then cap the combined score at ±1. Round to a whole lot only if it differs from the current position by at least 0.8.

## Evidence and limits

The 0.90 demand-pressure threshold belongs to an older model. The Friday rule tests presence. In the post-session comparison the blend replay returned +3.72% against +1.07% for the version before the Friday rule. All candidate replays share one path. The blend alone placed orders and the replay overstated its profit by $272.17.

**Simulator result** · Profit was $36,888.50 (+3.69%) with annualized Sharpe 5.01 and 76 completed trades.

## Offline review

Use the [round directory](../../practice_chall/muniquant_qualifier_history%209) for the three local CSVs. Run from the repository root with the virtual environment activated.

```sh
cd "practice_chall/muniquant_qualifier_history 9"
python -m unittest test_bot
python backtest.py --mode blend
python backtest.py --mode blend --delay 1
```
