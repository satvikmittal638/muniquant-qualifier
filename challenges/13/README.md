[All challenges](../../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 13 · Energy news with a Tuesday regime test

[LiveStrategy](../../practice_chall/muniquant_qualifier_history%2013/my_bot.py) · [Parent replay](../../practice_chall/muniquant_qualifier_history%2013/backtest.py) · [Deployment study](../../practice_chall/muniquant_qualifier_history%2013/research/deployment.py) · [Signal tests](../../practice_chall/muniquant_qualifier_history%2013/research/links.py) · [Rebuild script](../../practice_chall/muniquant_qualifier_history%2013/research/rebuild.sh)

## Strategy

On Monday and Tuesday fade the three-day log return by one lot when its magnitude exceeds 0.75 × √3 times the prior 20 daily returns’ sample standard deviation. Stay flat inside the band.

From Wednesday through Friday give +1 each for positive after-close and positive pre-open ENERGY_COSTS and −1 for negative after-close ENERGY_COSTS. Each flag requires strength at least 0.60. Scores −1, 0, 1 and 2 produce targets −3, 0, +1 and +2. All three flags together mean flat. After a positive three-day move reduce longs by one lot. Reassess daily.

A separate detector starts off and scores completed Tuesdays against an older model. It requires two observations and cumulative log likelihood ratio at least 4, limiting each contribution to ±6. While active it replaces the other rules. A positive Monday evening energy item of any strength means −1 Tuesday. Its absence means +4 Tuesday then −1 Wednesday. Other targets are flat.

## Evidence and limits

Eight of nine nonoverlapping replays were profitable. The detector activated in the first six and stayed off in the last three. Resetting its state at each window matters. The default backtest runs the earlier parent strategy. Use the deployment study to evaluate Link C specifically.

**Simulator result** · Ending equity was $1,012,090 (+1.21%) with Sharpe 2.23 and 47 completed trades.

## Offline review

Use the [round directory](../../practice_chall/muniquant_qualifier_history%2013) for the three local CSVs. Run from the repository root with the virtual environment activated.

```sh
cd "practice_chall/muniquant_qualifier_history 13"
python -m unittest test_bot
python backtest.py
python research/deployment.py
```
