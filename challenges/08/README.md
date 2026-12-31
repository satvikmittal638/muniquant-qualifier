[All challenges](../../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 08 · Friday energy and price reversals

[Bot](../../practice_chall/muniquant_qualifier_history%208/my_bot.py) · [Portfolio study](../../practice_chall/muniquant_qualifier_history%208/research/final_backtest.py) · [Friday and moving-average checks](../../practice_chall/muniquant_qualifier_history%208/research/deep_sma_and_fri_check.py) · [Regime studies](../../practice_chall/muniquant_qualifier_history%208/research)

## Strategy

The bot adds four exposure signals and a rolling weekday adjustment. A positive exposure buys the instrument. Negative exposure sells it.

| Component | Direction | Weight |
|---|---|---:|
| Friday from 10:00 to close | Fade the net sign of pre-open ENERGY_COSTS. | 1.00 |
| Each day | Fade the sign of the daily return two sessions ago. | 0.35 |
| Opening hour | Fade the previous 17:00, 18:00 and 19:00 returns averaged with weights 0.25, 0.50 and 1 when the absolute average reaches 35 bp. | 0.80 |
| Each day | Fade deviation from the prior 60 opening prices’ mean. Scale linearly to saturation at 8%. | 0.25 |

The old weekday pattern shorts Monday without negative pre-open MACRO, shorts Wednesday without positive after-close PRODUCTION and buys Friday without negative pre-open INVENTORIES. It needs at least four observations over 60 completed days, aligned mean above 120 bp, t above 4 and hit rate at least 80%. When active, the opposite news state gets a smaller reverse weight of 0.20. When inactive, a populated overnight batch permits an opposite tilt of 0.30 on the absence events. Limit net exposure to one times equity and at most 20 lots.

## Evidence and limits

The lag-two raw return autocorrelation moved from −0.114 in 2021–24 to −0.010 in 2025. This weakens a simple stationary explanation. The research replay compares variants and uses its own implementation. Treat it as a sensitivity study. The bot file defines the final weights and trading logic.

## Offline review

Use the [round directory](../../practice_chall/muniquant_qualifier_history%208) for the three local CSVs. Run from the repository root with the virtual environment activated.

```sh
cd "practice_chall/muniquant_qualifier_history 8"
python research/final_backtest.py
```
