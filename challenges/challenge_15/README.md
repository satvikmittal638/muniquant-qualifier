[All challenges](../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 15 · Morning news pair with calendar and RSI

[Bot](my_bot.py) · [Detailed solution](SOLUTION.md) · [Profit attribution](ATTRIBUTION.md) · [Replay](backtest15.py) · [Feature search](research15.py) · [Robustness](robustness15.py)

**[Team result](../../README.md#recorded-simulator-results) · 2026-12-30** · +3.07% return · Sharpe 4.04 · 128 completed trades

The session earned $30,738.50 across 296 fills. The final position was flat.

## Strategy

Use the weekday target until positive INVENTORIES and TRADE_POLICY stories published between 08:00 and 11:59 on the same date both become tradable. Then replace the weekday target with the pair position through the close.

| Day | Base without the pair | With pair |
|---|---|---:|
| Monday | −2 July–December, otherwise flat | +3 |
| Tuesday | +3 at 08:00 after a down Monday. From 09:00 use −1 after a five-day gain. Otherwise flat. | +4 |
| Wednesday | −1 from 14:00, otherwise flat | +4 |
| Thursday | Flat | +4 |
| Friday | +2 | +5 |

1. At the open, halve the base magnitude, rounding up, if the previous 60 hourly log returns have RMS above 0.40%.
2. Use one lot for Wilder RSI(14). Buy at 30 or below, sell at 70 or above and exit at 50. Follow this hypothetical position if the trailing 1,440 bars of gross returns are positive, invert if negative and abstain during warm-up or a tie. Cap the resulting position at ±5.
3. At the first eligible bar of negative ANALYST_RESEARCH, check whether the prior 60 bars gained strictly more than 1%. If so subtract one lot for 12 trading bars. Refresh the timer on another qualifying story without stacking. Keep the final target within ±5.

## Evidence and limits

The six-year replay returned +42.17%, dropping to +30.52% with a one-bar delay. Removing the morning pair reduced it to +28.26%. The pair contributed an estimated $15,310 during the final 137 simulator days where attribution was available. The first 33 days are unallocated. The analyst rule improved nine historical windows but the adjusted significance estimate was about 0.10 across 486 related tests. Repeated searches weaken the evidence for that addition.

The research command below builds feature_screen.csv before the extended tests. The attribution script separately requires private session records.

## Offline review

Place the three local CSVs beside this README. Run from the repository root with the virtual environment activated.

```sh
cd challenges/challenge_15
python backtest15.py
python research15.py
python -m unittest test_challenge15 test_research15
```
