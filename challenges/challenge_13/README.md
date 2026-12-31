[All challenges](../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 13 · Energy news with a Tuesday regime test

[LiveStrategy](my_bot.py) · [Parent replay](backtest.py) · [Deployment study](research/deployment.py) · [Signal tests](research/links.py) · [Rebuild script](research/rebuild.sh)

**[Team result](../../README.md#recorded-simulator-results) · 2026-12-28** · +1.21% return · Sharpe 2.23 · 47 completed trades

Ending equity was $1,012,090.

## Strategy

On Monday and Tuesday fade the three-day log return by one lot when its magnitude exceeds 0.75 × √3 times the prior 20 daily returns’ sample standard deviation. Stay flat inside the band.

From Wednesday through Friday give +1 each for positive after-close and positive pre-open ENERGY_COSTS and −1 for negative after-close ENERGY_COSTS. Each flag requires strength at least 0.60. Scores −1, 0, 1 and 2 produce targets −3, 0, +1 and +2. All three flags together mean flat. After a positive three-day move reduce longs by one lot. Reassess daily.

A separate detector starts off and scores completed Tuesdays against an older model. It requires two observations and cumulative log likelihood ratio at least 4, limiting each contribution to ±6. While active it replaces the other rules. A positive Monday evening energy item of any strength means −1 Tuesday. Its absence means +4 Tuesday then −1 Wednesday. Other targets are flat.

## Evidence and limits

Eight of nine nonoverlapping replays were profitable. The detector activated in the first six and stayed off in the last three. Resetting its state at each window matters. The default backtest runs the earlier parent strategy. Use the deployment study to evaluate Link C specifically.

## Offline review

Place the three local CSVs beside this README. Run from the repository root with the virtual environment activated.

```sh
cd challenges/challenge_13
python -m unittest test_bot
python backtest.py
python research/deployment.py
```
