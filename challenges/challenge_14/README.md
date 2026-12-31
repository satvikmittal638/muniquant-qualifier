[All challenges](../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 14 · Tuesday geopolitics and one-hour macro news

[Forecast and optimization](strategy.py) · [Runner](my_bot.py) · [Replay](backtest.py) · [Timing](execution.py) · [Robustness](robustness.py)

**[Team result](../../README.md#recorded-simulator-results) · 2026-12-29** · +7.94% return · Sharpe 6.60 · 112 completed trades

The final account showed $1,079,418.50 in equity (+7.94185%) and zero open lots. The website supplied the final Sharpe. The independent replay covered the first 1,949 of 2,040 bars before the API reset.

## Strategy

At Tuesday’s 08:00 open, require a complete opening batch. Set the expected hourly move through the close to +13.5 bp if Monday evening lacked positive GEOPOLITICS and −3.5 bp if it appeared. Positive intraday MACRO adds +13.5 bp for the first eligible hour on any day. The inventory forecast is disabled.

At every decision, work backward from a flat close over integer lot positions from −5 to +5. Subtract 2.5 bp per lot of turnover and a quadratic holding penalty from expected gains. Estimate risk from hourly volatility seasonality and exponentially weighted normalized squared returns with a 36-bar half-life. The first move is limited to five lots of change. Replan as news arrives.

## Evidence and limits

A one-hour delay erased standalone macro profitability in both later windows. Inventory shorts weakened in the later sample and hurt both windows. The final two 170-day replays returned +1.06% and +9.01%. They helped select the final strategy. Their spread illustrates sensitivity to which path the simulator draws.

## Offline review

Place the three local CSVs beside this README. Run from the repository root with the virtual environment activated.

```sh
cd challenges/challenge_14
python -m unittest test_bot
python backtest.py
```
