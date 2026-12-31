# MuniQuant qualifier

A collection of trading bots, historical replays and tests for independent synthetic commodity markets. Start with a challenge below for the signal definitions, entry and exit times, position sizes, evidence, limitations and links to the implementation.

[Offline setup](#offline-setup) · [Data and replay guide](docs/replay.md) · [Simulator results](#recorded-simulator-results) · [Challenge 15 solution](practice_chall/muniquant_qualifier_history%2015/SOLUTION.md)

## Strategy index

The original download sequence begins with an unnumbered practice market, followed by Challenges 2–15. The table identifies the implementation described in each guide. Some rounds have multiple research candidates.

| Round | Signal and strategy | Implementation |
|---|---|---|
| [Practice](challenges/practice/README.md) | Practice harness | Research baselines |
| [02](challenges/02/README.md) | Regularized return ensemble | v4 bot |
| [03](challenges/03/README.md) | Opening news with volume confirmation | adaptive_open_volume |
| [04](challenges/04/README.md) | Inventory states and paired news | strong.capped |
| [05](challenges/05/README.md) | Opening inventory with fallback trades | prefer_quiet50 |
| [06](challenges/06/README.md) | Delayed trade-policy reaction | Daily rule and v2 |
| [07](challenges/07/README.md) | Timed analyst reports | Version 3 |
| [08](challenges/08/README.md) | Friday energy and price reversals | v2o |
| [09](challenges/09/README.md) | Friday demand and delayed reversals | blend |
| [10](challenges/10/README.md) | Energy impulses and intraday reversals | Fourth-rise rule |
| [11](challenges/11/README.md) | Production news with volatility sizing | Short-only rule |
| [12](challenges/12/README.md) | Supply, analyst timing and production | 60-day half-life |
| [13](challenges/13/README.md) | Energy news with a Tuesday regime test | Link C |
| [14](challenges/14/README.md) | Tuesday geopolitics and one-hour macro news | Dynamic sizing |
| [15](challenges/15/README.md) | Morning news pair with calendar and RSI | Final simulator bot |

## Recorded simulator results

These are the completed sessions with result summaries used in the guides. Each started with $1 million. A missing round means no result is quoted here. The replays in the individual chapters use historical inputs and are reported separately.

| Round | Net return | Reported Sharpe | Trades |
|---|---:|---:|---:|
| [03](challenges/03/README.md) | +1.38% | 2.04 | 43 |
| [04](challenges/04/README.md) | −0.88% | −1.04 | 71 |
| [05](challenges/05/README.md) | +0.32% | 0.62 | 58 |
| [09](challenges/09/README.md) | +3.69% | 5.01 | 76 |
| [12](challenges/12/README.md) | +3.24% | 4.01 | 86 |
| [13](challenges/13/README.md) | +1.21% | 2.23 | 47 |
| [14](challenges/14/README.md) | +7.94% | Unavailable | 112 |
| [15](challenges/15/README.md) | +3.07% | 4.04 | 128 |

Challenge 14 had the largest return in this table. Its two inputs were Tuesday geopolitics and positive intraday macro news. Challenge 9 had the highest available reported Sharpe. Each bot faced a different path, so these numbers cannot rank the strategies on equal footing.

For a closer look at signal contribution, see [Challenge 15 attribution](practice_chall/muniquant_qualifier_history%2015/ATTRIBUTION.md). The morning inventory and trade-policy pair contributed an estimated $15,310 during the 137 days with usable attribution records. The whole bot made $30,738.50 over 170 days.

## Offline setup

Use a Git checkout with symlink support on macOS or Linux. Python 3.12 was used for verification. Run these commands from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q -rs
```

**Known issue in Challenge 2** · The [standalone v4 verifier](challenges/02/README.md#verification-status) stops at the streaming versus batch score comparison. Its saved model is unverified.

The default suite exercises the shared code and early strategies offline. On a source-only checkout, 58 tests pass and seven integration tests skip with their missing inputs listed. Restoring the local fixtures enables all 65. The eight round-specific suites add 94 tests. See the [test matrix and data layout](docs/replay.md) before running a backtest.

For exploratory scripts that use LightGBM or XGBoost, also install the optional research dependencies with `python -m pip install -e '.[research]'`.

## Code map

| Directory | Contents |
|---|---|
| [challenges](challenges) | Strategy guides and early-round packages. Root package links preserve Python imports. |
| [practice_chall](practice_chall) | Per-market sources, client and template files, later bots, experiments and replay scripts. |
| [harness](harness) | Data validation, clock, strategy selection, simulation, order handling, mock exchange and reporting. |
| [tests](tests) | Offline regression tests and integration checks. |
| [chall4_bot](chall4_bot) · [chall4_research](chall4_research) · [chall5_lab](chall5_lab) | Earlier implementation, independent studies and Challenge 5 research. |
| [engine_study](engine_study) | Cross-round experiments. Keep them separate from single-round strategy evaluation. |
| [reference](reference/muniquant_kit/kit) · [client](api-guide/raw/muniquant_client.py) | Starter kit and the reviewed client loaded by the harness. |
| [tools](tools) | Local workspace indexing utility. Its original layout includes downloads and session directories outside this archive. |

## Scope

This private source archive omits participant-only price and news files, account credentials, session logs, fitted models and generated reports. It contains a pre-session market specification used as a test fixture. Use only your own authorized inputs and keep each challenge separate.

The simulator runners are historical programs. Some can send orders when authenticated and several enforce a specific session date, code fingerprint or local approval record. Use the offline commands in the guides for reproduction. Keep those safeguards in place.
