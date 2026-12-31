[All challenges](../../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 04 · Inventory states and paired news

[Selected policy](chall4_lab/policy.py) · [Runner](chall4_lab/live.py) · [Replay](chall4_lab/replay.py) · [Earlier policy](../../chall4_bot/policy.py) · [Research](../../chall4_research)

## Strategy

Read the complete opening batch. An empty batch yields zero. For a populated batch, build the daily lot target in four steps.

1. Both signs of pre-open INVENTORIES contribute +1. Neither contributes −1. One sign contributes zero.
2. Add two once for positive after-close INVENTORIES. Subtract one for positive intraday INVENTORIES on the preceding trading day.
3. Multiply the signs of net opening GEOPOLITICS and TRADE_POLICY. Add the product.
4. Multiply the opening ENERGY_COSTS direction by the sum of pre-open TRADE_POLICY and after-close GEOPOLITICS directions. Add just the sign of this product.

Clamp the result to ±2 lots and hold for the day. Each topic direction uses positive count minus negative count, with ties assigned zero. The first session entry waits for the first completed bar.

## Evidence and limits

The selected policy lives in chall4_lab. The earlier chall4_bot policy remains available for comparison. In the last three 170-day windows the research comparison improved the scaled Sharpe from 2.08 to 2.98. Both the practice market and the previously reserved period had been examined. Those windows describe sensitivity and cannot serve as an untouched test. An incomplete but plausible opening batch can also mimic missing news.

**Simulator result** · Ending equity was $991,247.50 (−0.88%), with reported Sharpe −1.04 and 71 trades.

## Offline review

Use the [round directory](../../practice_chall/muniquant_qualifier_history%204) for the three local CSVs. Run from the repository root with the virtual environment activated.

```sh
python -m pytest -q tests/test_chall4.py tests/test_chall4_lab.py
```
