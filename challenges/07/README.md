[All challenges](../../README.md) · [Data and replay guide](../../docs/replay.md)

# Challenge 07 · Timed analyst reports

[Bot](../../practice_chall/muniquant_qualifier_history%207/my_bot.py) · [Replay](../../practice_chall/muniquant_qualifier_history%207/backtest.py) · [Sizing](../../practice_chall/muniquant_qualifier_history%207/sizing_checks.py) · [Execution](../../practice_chall/muniquant_qualifier_history%207/execution.py) · [Tests](../../practice_chall/muniquant_qualifier_history%207/test_bot.py)

## Strategy

A positive intraday ANALYST_RESEARCH report sets a long target. Use the latest eligible report, with no accumulation for repeats. Positive pre-open PHYSICAL_DEMAND increases size.

| Publication hour | Normal lots | With demand | Target schedule |
|---|---:|---:|---|
| 10 | 1 | 2 | Enter 14:00, exit 16:00 |
| 11 | 2 | 4 | Enter 14:00, exit 16:00 |
| 12 | 1 / 2 / 1 | 2 / 4 / 2 | Targets at 13:00, 14:00 and 15:00, exit 16:00 |
| 13 | 4 | 5 | Enter 14:00, retain two lots at 16:00, exit 17:00 |

The code indexes the first tradable hour, one later than the publication hour shown. No report means zero exposure.

## Evidence and limits

The v3 replay returned +14.15% across 1,305 days with hourly Sharpe 0.0553. Version 2 earned slightly more (+14.29%) with lower hourly Sharpe (0.0499). The 14:00–16:00 move averaged +20.73 bp on 359 historical signal days versus −2.55 bp otherwise. The first 850 and last 455 days had similar conditional means. Only 33 cases combined a report first eligible at 14:00 with the demand flag. The average effect has more support than the exact five-lot schedule.

## Offline review

Use the [round directory](../../practice_chall/muniquant_qualifier_history%207) for the three local CSVs. Run from the repository root with the virtual environment activated.

```sh
cd "practice_chall/muniquant_qualifier_history 7"
python -m unittest test_bot
python backtest.py
```
