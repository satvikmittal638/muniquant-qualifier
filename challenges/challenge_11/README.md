[All challenges](../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 11 · Production news with volatility sizing

[Bot](my_bot.py) · [Replay](backtest.py) · [Uncertainty](uncertainty.py) · [News check](news_check.py) · [Research](research)

**[Team result](../../README.md#recorded-simulator-results) · 2026-12-26** · +2.13% return · Sharpe 2.64 · 22 completed trades

The final account balance was $1,021,256.75.

## Strategy

At 08:00, short on any positive pre-open PRODUCTION story with strength at least 0.60. Hold through the day. For consecutive qualifying days carry the short and resize. Otherwise cover at the close. The first session order must wait for the first tick.

Start from 20% of equity at 30 bp hourly volatility. Multiply by (30² / estimated variance in bp²) raised to 0.75. Update variance from complete daily sets of hourly squared returns using an eight-day exponential span. Round to lots and cap by both 25% of equity and five lots.

## Evidence and limits

An older Thursday news effect faded. The production rule retained a negative association in both earlier and later samples. In the final 170-day holdout the replay earned +3.16% with 18 wins among 20 completed trades. Delaying execution one hour reduced it to +2.40%. Doubling fees returned +3.01%. Twenty trades leave substantial uncertainty about the true win rate and the exact strength threshold.

## Offline review

Place the three local CSVs beside this README. Run from the repository root with the virtual environment activated.

```sh
cd challenges/challenge_11
python -m unittest test_bot
python backtest.py
```
