[All challenges](../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 10 · Energy impulses and intraday reversals

[Bot](my_bot.py) · [Replay](backtest.py) · [Walk-forward](walk_forward.py) · [Scenarios](scenarios.py) · [Tests](test_bot.py)

**[Team result](../../README.md#recorded-simulator-results) · 2026-12-25** · 0.00% return · Sharpe 0.01 · 165 completed trades

The website rounds returns to two decimal places, so the displayed 0.00% does not establish an exact zero-dollar profit.

## Strategy

Use the largest eligible positive ENERGY_COSTS signal for one bar. Buy three lots at 08:00 or one lot intraday. Negative news contributes zero. Combine this trade with three price rules.

* After three consecutive rising bars in the same day, short one lot for two bars. Refresh only if two full bars remain.
* After at least four rises and at least a 60 bp gain over the latest three bars, short one extra lot with its own two-bar timer.
* If 09:00, 10:00 and 11:00 all rose, short one lot from noon until 15:00. If all fell, buy one. A flat bar cancels the setup.

Net the targets before trading, within ±3 lots. For example, two active shorts plus an intraday energy signal leave one lot short. Streaks reset at the new trading day.

## Evidence and limits

The full historical replay returned +9.08% over 1,427 completed trades, hourly Sharpe 0.03004 and maximum drawdown 0.76%. The energy response was stronger in recent periods. Several 170-day windows lost money. Test one-bar delays because a late order can miss the entire news effect.

## Offline review

Place the three local CSVs beside this README. Run from the repository root with the virtual environment activated.

```sh
cd challenges/challenge_10
python -m unittest test_bot
python backtest.py
```
