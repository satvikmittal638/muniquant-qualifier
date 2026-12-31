[All challenges](../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 02 · Regularized return ensemble

[Features and controller](bot/features_live.py) · [Training](bot/train_and_verify.py) · [Runner](bot/run_bot.py)

**[Team result](../../README.md#recorded-simulator-results) · 2026-12-17** · +1.45% return · Sharpe 1.85 · 33 completed trades

The history ends on December 16. The archived runner defaults to December 21, so the December 17 team result cannot be attributed to this v4 implementation from the available records.

## Strategy

The target is the next 12 trading bars’ return from the current open. The v4 code combines two ridge regressions and an elastic net. Two models use state estimates from Kalman filters, cumulative changes and volatility mixtures. The third uses entropy and frequency features. All three also see momentum, distance from moving averages, inventory and geopolitics news, opening news and statistics of similar historical observations.

Standardize each prediction by its development-period prediction dispersion, then average. Enter long above one development standard deviation of the ensemble and short below its negative. Hold until the directional score falls below 30% of the entry threshold, or reverse when the opposite threshold is crossed. Start flat. The runner defaults to one lot.

## Evidence and limits

Training purges overlapping 12-bar outcomes and spaces neighbor observations by at least 60 bars. Compare the reserved-window results with the one-bar delay and doubled-cost runs. The broader v3 feature search is background research. The v4 columns and model factories determine the bot. The final model bundle refits on available history, so evaluate the held-out predictions before refitting.

## Verification status

The one-lot batch replay in the reserved 170 days returned +1.86% with 50 trades, annualized Sharpe 3.22 and maximum drawdown 0.29%. Annualized Sharpe fell to 2.93 with double costs and 3.19 with a one-bar delay.

**The standalone verifier stops at Gate 1.** On Python 3.12 the streaming and batch scores differed beyond the required tolerance in 187 of 201 comparisons. The maximum absolute difference was 0.00025847 with absolute and relative tolerances set to 1e-9. The check stops before testing equality of lot targets. The effect on orders is unknown. The model file is written before validation, so its presence cannot establish readiness. Keep this version offline.

## Offline review

Place the three local CSVs beside this README. Run from the repository root with the virtual environment activated.

```sh
python -m challenges.challenge_02.bot.train_and_verify
```
