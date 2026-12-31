[All challenges](../../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 03 · Opening news with volume confirmation

[Selected policy](chall3_bot/adaptive.py) · [Base timing](chall3_bot/rules.py) · [Runner](chall3_bot/live.py) · [Review](chall3_review/review.py)

## Strategy

At the open, sum signed counts separately for MACRO and TRADE_POLICY across after-close and pre-open news. Add each category’s sign. If the sum is nonnegative, add one long vote each for negative pre-open PRODUCTION and positive after-close GEOPOLITICS.

The optional Tuesday rule shorts when positive after-close PRODUCTION is present and goes long otherwise. Wednesday goes long on negative pre-open GEOPOLITICS and short otherwise. These votes require a trailing 120-day net score above three standard errors. The score deducts 5 bp per active day.

Limit the daily position to two lots, or one if the last 120 hourly returns have sample volatility above 60 bp. At 11:00, double a one-lot position only if the cap permits it, the price has moved in favor and first-three-bar volume exceeds the preceding 20-day median. Recompute at the next opening batch.

## Evidence and limits

The calendar filter was inactive at launch. The 18 trades with agreement between both core categories contributed $14,951.50. The 12 trades with one core vote earned $3,453.25. The 13 trades initiated by rare headlines alone lost $4,587.75. Inspect attribution by group before interpreting the aggregate result.

**Simulator result** · Equity rose by $13,817 (+1.38%). Reported Sharpe was 2.04 with 43 completed trades.

## Offline review

Use the [round directory](../../practice_chall/muniquant_qualifier_history%203) for the three local CSVs. Run from the repository root with the virtual environment activated.

```sh
python -m pytest -q tests/test_chall3_adaptive.py tests/test_chall3_context.py tests/test_chall3_news.py
```
