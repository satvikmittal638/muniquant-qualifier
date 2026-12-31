[All challenges](../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 05 · Opening inventory with fallback trades

[Policy](lab/extensions/priority.py) · [Opening score](lab/policy.py) · [Runner](lab/my_bot.py) · [Replication](lab/extensions/replicate.py) · [Verification](lab/extensions/verify.py) · [Robustness](lab/extensions/robust.py)

**[Team result](../../README.md#recorded-simulator-results) · 2026-12-20** · +0.32% return · Sharpe 0.62 · 58 completed trades

Ending equity was $1,003,228.75.

## Strategy

The recorded release enabled prefer_quiet50. Use the first nonzero target in this order.

1. **Inventory** · At 08:00, sum positive INVENTORIES strengths and subtract negative strengths in the eligible batch. Subtract 0.40. At +1 or above go long four lots, at −1 or below go short four. This override lasts one hour.
2. **Price reversal** · Fade a price change strictly beyond ±5% over 60 completed bars for 60 bars, one lot. Its timer keeps running during an inventory override.
3. **Missing headlines** · In a populated opening batch, add one each for missing negative after-close MACRO and missing negative pre-open PHYSICAL_DEMAND. Subtract one each for missing positive after-close INVENTORIES and missing positive pre-open TRADE_POLICY. Trade the sign for one lot. Disable only this component on Thursdays or when 60-bar log-return RMS exceeds 50 bp.

A zero target means flat. Each new opening batch resets the headline state.

## Evidence and limits

The frozen pair_high baseline includes twice the signed SUPPLY_DISRUPTION strength in its inventory score and failed its doubled-fee check. The later priority rule had a pooled scaled Sharpe of 2.46 across three recent replays versus 2.23 for inventory alone. These were inspected windows. Check the one-hour entry with realistic delays and remember that a missing headline can also indicate a feed problem.

## Offline review

Place the three local CSVs beside this README. Run from the repository root with the virtual environment activated.

```sh
mkdir -p challenges/challenge_05/lab/extensions/results
python -m challenges.challenge_05.lab.extensions.replicate
python -m challenges.challenge_05.lab.extensions.verify
```
