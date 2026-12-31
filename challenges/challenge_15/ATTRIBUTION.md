# Which rules earned the most?

The morning trade was the biggest contributor. The bot went long once both inventory and trade-policy news were positive and tradable that morning. It held that base position through the close. The Tuesday opening long and the adaptive RSI adjustment also helped.

| Rule | Estimated final 137 live days | Six-year historical replay |
|---|---:|---:|
| Morning pair | +$15,310 | +$147,384 |
| Tuesday opening long after a down Monday | +$3,922 | +$39,260 |
| Adaptive RSI adjustment | +$3,053 | +$50,310 |
| July–December Monday short | +$2,535 | +$73,030 |
| Negative analyst news after a rally | +$83 | +$26,707 |
| Tuesday later short | −$199 | +$25,380 |
| Wednesday afternoon short | −$247 | +$17,151 |
| Friday long outside pair exposure | −$1,664 | +$42,467 |

Only the combined bot traded live. Its full 170-day gain was $30,738.50 with official Sharpe of 4.04. The retained feed provided 1,722 bars beginning at zero-based step 318. After warming up the five-day return, volatility and analyst timer, the attribution begins flat at step 396. The account was flat through the checkpoint at step 398, with $1,007,955.25. This leaves $7,955.25 unallocated in the first 33 days and $22,783.25 in the final 137. No early earnings were extrapolated.

The [attribution code](attribution15.py) assigns the base target to the pair when it overrides the calendar, then books the analyst adjustment and the remaining observed lots to RSI. The RSI figure includes any residual differences in reconstructing targets. It uses the logged net fills and the known delayed entry at step 1,248. Fees at 2.5 bp per side are shared in proportion to changes in the executed direction. The reconstructed subtotal of $22,791.87 is $8.62 above the account change. Fill price rounding and approximate costs limit precision. This is a decomposition of net holdings, not separate accounts.

In a separate historical test, disabling the morning pair and allowing the weekday rule to keep trading reduced the full return from 42.17% to 28.26% and SR170 from 3.343 to 2.855. Removing high-volatility size reductions increased return to 48.42% and reduced SR170 to 3.086. The larger bets earned more dollars in that replay but scored worse on the qualifier objective.
