# Half-time draw evaluation

Full period results on 29,074 matches

| Full period | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Best baseline | Market | Market | Market |
| Model A | no difference shown | no difference shown | no difference shown |
| Model B | worse | worse | worse |

The same baselines led after exclusion of the shared test date. Both comparison methods kept their original conclusions.

This replay uses the saved V4 models and the reconstructed training inputs. It measures historical probability estimates only. The original V3 file is absent. The default predictor uses different inputs. See [Stage 1 evidence](TRUTH.md) for the feature and split limitations.

## Stage 3 candidates

Validation selected candidate D. No candidate beat the calibrated market across the full test period.
Candidate D showed no difference on any probability metric. A, B and C had worse Brier scores and log loss.
No candidate showed an AUC difference. The results held after exclusion of the shared date.
Candidate names below refer to the new experiments. The V4 models above retain their original names.

| Forecast | AUC | Brier | Log loss | Brier difference from market (95% interval) |
| --- | --- | --- | --- | --- |
| Calibrated market | 0.556389 | 0.238898 | 0.670563 | Reference |
| Candidate A, logistic curve | 0.556372 | 0.239117 | 0.671012 | +0.000219 [0.000074, 0.000365] |
| Candidate B, league adjustment | 0.555282 | 0.239134 | 0.671067 | +0.000236 [0.000043, 0.000437] |
| Candidate C, favorite strength | 0.553489 | 0.239303 | 0.671426 | +0.000404 [0.000185, 0.000625] |
| Candidate D, two-part forecast | 0.555221 | 0.239040 | 0.670866 | +0.000142 [−0.000065, 0.000357] |

The separate replay used 723 fixtures with paired Pinnacle prices before kickoff.
Candidate D lost 5.14 hypothetical units on 235 bets. Its return was −2.187% with a 95% interval from −18.016% to +14.276%.
All candidate return differences from the market included zero in their intervals.
Every rule had a negative total when the net payout on wins fell by 2%.

See [the experiment report](STAGE3.md) for the data checks, selection, fixed stake rule and all group results.
Reproduce these rows from the saved forecasts with `source .venv/bin/activate && python -m src.experiments report`.

## Blind review of Stage 3 A

The AI filter did not improve the paper result. It rejected 46 selections, including 20 winners.
The difference was −2.75 units. The 95% interval ran from −18.315 to +12.221 units.
The calculation used 2,000 paired samples of 41 match dates with seed 42.

| Rule | Paper bets | Wins | Net units | Net units after a 2% cut to net winnings |
| --- | ---: | ---: | ---: | ---: |
| Stage 3 A | 71 | 25 | −9.93 | −10.6514 |
| AI keeps only | 25 | 5 | −12.68 | −12.8264 |

Stage 3 A remained frozen. Two additional team forecasts used 3,389 earlier fixtures through 2025-06-01.
The test contained 889 different fixtures from 2025-07-11 to 2025-12-22.
It covered Austria, Croatia, Czechia, Denmark, Poland, Romania and Switzerland.
The test dates overlap some earlier studies in other leagues. None of these test fixtures entered the fit.

The [archive](https://github.com/santos-guidev/Dados_Futebol/tree/4440cb0dd959fe6f2961ccdb23d83e92c1a62c2c/Bases_de_Dados/FootyStats) supplies explicit half-time scores and prices.
The forecast code selects fixture keys and the two sets of three prices from the test files.
A separate agent received anonymous identifiers, prices, forecasts and [review instructions](../.agents/skills/half-time-check/review.md).
It received no team names, dates, results or news. The code saved [all choices](agent-pilot.json) before it read outcome columns.
Eight selections lacked both team estimates. The archive lacks quote timestamps and cannot prove price availability.
This historical pilot cannot measure the additional effect of live news.

Use the last command below for the saved report. In a fresh checkout, the first command downloads the pinned workbooks.
The second command replays the original decisions. It does not ask another AI to choose again.

```sh
source .venv/bin/activate && OPENBLAS_NUM_THREADS=1 python -m src.agent_pilot freeze
source .venv/bin/activate && python -m src.agent_pilot settle < docs/agent-pilot.json
source .venv/bin/activate && python -m src.agent_pilot report
```

Use `./half-time --report` for the separate prospective trial. Its first eligible date is 2026-12-16.
The comparison requires positive lower bounds for agent net units, stressed net units and the difference from Stage 3 A.
The live decision remains NO BET. The checks are in `tests/test_daily.py`.

## Player statistics and half-time draws

The player forecast had a higher Brier score than the calibrated half-time market.
Validation gave the player forecast zero weight. The combined forecast therefore matched the market on every test match.

| Forecast | AUC | Brier | Log loss | Brier difference from calibrated market (95% interval) |
| --- | ---: | ---: | ---: | --- |
| Training rate | 0.500000 | 0.238767 | 0.670512 | — |
| League rate | 0.512957 | 0.238625 | 0.670224 | — |
| Direct half-time market | 0.572558 | 0.235511 | 0.663784 | +0.000246 [−0.000361, +0.000848] |
| Calibrated half-time market | 0.572560 | 0.235265 | 0.663325 | Reference |
| Players | 0.522334 | 0.238336 | 0.669596 | +0.003071 [+0.001381, +0.004692] |
| Players and market | 0.572560 | 0.235265 | 0.663325 | 0 [0, 0] |

The model used prior shots and expected goals per start for each starter. Each starter also carried the team's past expected goals against per start.
The archive has no period flag. Only minutes 0 through 29 supplied these features. The target includes all first-half goals.
Full names matched within a fixture and side for 58,470 of 62,833 shots. The remaining shots count only toward team chances against.
This can understate individual rates. The model used fixed prior means for the equivalent of ten starts.

The fit used 3,152 matches through June 2023. Validation used 1,750 matches through June 2024.
Validation selected the penalties and the player weight. Player history stopped before July 2024.
The test used 2,782 fixtures from 2024-08-15 to 2026-02-02. Each forecast used that fixture's starters and market prices.
The code saved forecasts before it read the test scores. Earlier studies used many of these fixtures.
The archives lack publication times for lineups and quotes. This comparison cannot establish a live advantage.

Independent Poisson goal counts gave each side a first-half score. The study simulated 20,000 halves per fixture with seed 42.
The table uses the exact probability of equal scores under the same model. The intervals use 2,000 paired samples of match dates.

Run `source .venv/bin/activate && python -m src.player_study report` for the saved ledger.
Read `data/processed/player_simulation/freeze.json` for periods, coverage, settings and hashes.
The report writes group scores and calibration bins to `data/processed/player_simulation/metrics.json`.
On a fresh copy with the pinned local data, run the same command with `freeze`, then `settle`, then `report`.
The checks are in `tests/test_player_simulation.py`.

## Changes to the starting team

A regular started at least four of the previous five available league matches in the same season.
The model counted missing regulars by their last recorded position and the difference in counts between teams.
The Premier League subset also used injury and doubt counts from FPL snapshots before midnight UTC on match day.

| Period | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| Five leagues | 2,708 | 1,508 | 2,301 |
| Premier League subset | 631 | 329 | 519 |

Training ends before July 2023. Validation ends before July 2024. Each test starts after validation.
All test predictions preceded settlement. The Stage 3 team statistics use results before July 2023 only.
Validation selected the regularization and the weights. The test used no V4 outputs.

| Forecast | Five leagues, Brier | Premier League, Brier |
| --- | ---: | ---: |
| Direct half-time market | 0.236667 | 0.229435 |
| Calibrated market | 0.236561 | 0.229134 |
| Market and lineup changes | 0.236687 | 0.229073 |
| Market and injury counts | — | 0.232684 |
| Market, injury counts and lineup changes | — | 0.232349 |
| Market controls and Stage 3 blend | 0.237210 | — |

The Brier difference for lineup changes versus the calibrated market was +0.000125. The paired 95% interval was −0.000172 to +0.000423.
The blend performed worse than the direct market. The 95% interval for that difference was +0.000161 to +0.000914.
The estimates use 2,000 paired date samples with seed 42.

These archives lack lineup publication and price observation times. The results measure a historical association.
Earlier studies used the same fixtures. No prospective return follows from these numbers.

Run `source .venv/bin/activate && python -m src.lineup_study report`. Read the split dates and weights with `cat data/processed/team_changes/run/freeze.json`.

## Scoreless first halves

The target here is 0–0. The direct benchmark uses the two first-half prices for under and over 0.5 goals.
The calibrated benchmark fits an isotonic curve on validation results. Lower Brier scores indicate smaller errors.
These tests use separate dates within each study. Earlier project work used the same match history.

| Inputs for the prior matches | Test matches | Direct | Calibrated | Price with goals and shots | Difference from direct (95% interval by date) |
| --- | ---: | ---: | ---: | ---: | --- |
| First 30 minutes, shots and expected goals | 1,709 | 0.194328 | 0.193422 | 0.192828 | −0.001500 [−0.003109, +0.000286] |
| First half, shots and shots on target | 2,315 | 0.209963 | 0.209910 | 0.209867 | −0.000096 [−0.001497, +0.001380] |

Neither test showed a clear gain over the direct or calibrated market. The paper rules lost 0.55 units on 6 bets and 11.88 units on 195 bets.
The archive lacks quote times. The replay cannot verify price availability.
For all half-time draws, the combined model had a slightly higher error than the direct draw market in both tests.

A separate test used [StatsBomb Open Data](https://github.com/statsbomb/open-data) for 342 later fixtures from the 2015/16 season.
Shots and expected goals at 0–0 reduced the Brier score from 0.193328 to 0.192479 against prior goals alone.
The paired interval was [−0.001505, −0.000227]. This test had no price benchmark.

Read the existing ledgers with `source .venv/bin/activate && python -m src.scoreless_study report`.
The output folder is `data/processed/scoreless/run/`. Each priced study has one test season.
Its metrics JSON includes that period and each league, with intervals and ten calibration bins.
The summary uses whole dates for paired Brier differences and paper returns. The detailed tables resample matches.

Use these commands in a fresh checkout for the full replay. Only the first command needs public network access.
The second and third commands refuse to replace the saved run.

```sh
source .venv/bin/activate && python -m src.scoreless_study fetch
source .venv/bin/activate && python -m src.scoreless_study freeze
source .venv/bin/activate && python -m src.scoreless_study settle
source .venv/bin/activate && python -m src.scoreless_study report
```

## Stage 2 method

Reproduce the tables from the project root.

```sh
source .venv/bin/activate && python -m src.evaluate --reference --repeats 2000 --seed 42
```

| Partition | First date | Last date | Matches |
| --- | --- | --- | --- |
| Train | 1995-07-19 | 2018-08-19 | 135,678 |
| Validation | 2018-08-19 | 2022-04-30 | 29,074 |
| Test | 2022-04-30 | 2026-02-22 | 29,074 |

The partitions share boundary dates at train/validation (2018-08-19), validation/test (2022-04-30). Match identifiers are disjoint.

The separate check after validation excludes 73 test matches on the final validation date. It keeps all fitted forecasts fixed. It cannot remove earlier overlap or feature leakage.

The replay merges the bundled V2 history with Understat expected goals in memory. It uses the cutoff and positional split from the reference metrics. It checks both models against the saved test AUC and Brier scores before the comparison. The evaluator uses double precision for all scores. The reference fit reused validation data for model selection and calibration.

Constant uses the train draw rate (0.427239). League uses each league’s train rate. The global rate replaced unavailable league rates for 0 test matches.

Market uses the normalized full-time draw probability. Isotonic regression fits half-time outcomes on validation matches only. The forecast limits are 0.01 and 0.99.

The test table lacks season labels for 189 matches. These rows use July through June. Season 2122 denotes 2021–22. Season tables include only the dates within the test period.

Higher AUC is better. Ties receive half credit. Lower Brier score and lower natural-log loss are better. Only log loss limits probabilities to [1e-15, 1 − 1e-15].

Brackets give 95% percentile intervals from 2,000 paired bootstrap samples per group with seed 42. Each sample draws matches with replacement at the original group size. All forecasts use the same draws. The intervals condition on the fitted forecasts. They do not account for time dependence or multiple comparisons.

Each difference equals the model score minus the strongest baseline score for that group and metric. Fixed intervals use the observed winner. Ties use the first listed winner. Reselected intervals use the best baseline in each sample. An interval that includes zero gives “no difference shown”. The comparisons use unrounded values.

Valid counts exclude samples with undefined results. AUC requires both outcomes. Empty calibration bins have no mean or rate. Each bin includes its lower boundary. The final bin includes 1. The forecast and draw-rate intervals use the same nonempty samples.

## Results by group

The counts below compare each model with the strongest observed baseline in each group. Treat these comparisons as exploratory. The intervals have no adjustment for multiple comparisons.

| Group | Total | Model | Metric | Better | No difference shown | Worse | Unavailable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Season | 5 | Model A | AUC | 0 | 5 | 0 | 0 |
| Season | 5 | Model B | AUC | 0 | 1 | 4 | 0 |
| Season | 5 | Model A | Brier | 0 | 5 | 0 | 0 |
| Season | 5 | Model B | Brier | 0 | 0 | 5 | 0 |
| Season | 5 | Model A | Log loss | 0 | 5 | 0 | 0 |
| Season | 5 | Model B | Log loss | 0 | 0 | 5 | 0 |
| League | 22 | Model A | AUC | 0 | 22 | 0 | 0 |
| League | 22 | Model B | AUC | 1 | 18 | 3 | 0 |
| League | 22 | Model A | Brier | 1 | 21 | 0 | 0 |
| League | 22 | Model B | Brier | 0 | 15 | 7 | 0 |
| League | 22 | Model A | Log loss | 1 | 21 | 0 | 0 |
| League | 22 | Model B | Log loss | 0 | 15 | 7 | 0 |

## Full period

29,074 matches. 11,831 half-time draws (40.69%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.241750 [0.240934, 0.242556] | 0.676567 [0.674924, 0.678190] |
| League | 0.523870 [0.517130, 0.530798] | 0.241369 [0.240494, 0.242202] | 0.675781 [0.674017, 0.677470] |
| Market | 0.556389 [0.549915, 0.562950] | 0.238898 [0.237827, 0.239925] | 0.670563 [0.668402, 0.672662] |
| Model A | 0.558232 [0.552094, 0.564861] | 0.238713 [0.237628, 0.239799] | 0.670204 [0.667887, 0.672482] |
| Model B | 0.533879 [0.527416, 0.540726] | 0.240548 [0.239495, 0.241553] | 0.674218 [0.672009, 0.676334] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.001843 | [-0.000727, 0.004269] | no difference shown | [-0.000727, 0.004269] | no difference shown | 2000 |
| Model B | AUC | Market | -0.022509 | [-0.029606, -0.015637] | worse | [-0.029606, -0.015637] | worse | 2000 |
| Model A | Brier | Market | -0.000185 | [-0.000379, 0.000008] | no difference shown | [-0.000379, 0.000008] | no difference shown | 2000 |
| Model B | Brier | Market | 0.001650 | [0.001207, 0.002100] | worse | [0.001207, 0.002100] | worse | 2000 |
| Model A | Log loss | Market | -0.000359 | [-0.000796, 0.000113] | no difference shown | [-0.000796, 0.000113] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.003655 | [0.002666, 0.004711] | worse | [0.002666, 0.004711] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 29074 | 0.427239 | [0.427239, 0.427239] | 0.406927 | [0.401320, 0.412465] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 2499 | 0.386149 | [0.386048, 0.386255] | 0.386955 | [0.366845, 0.404500] | 2000 |
| League | [0.4, 0.5) | 26575 | 0.430530 | [0.430308, 0.430754] | 0.408805 | [0.402987, 0.414587] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 2 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1737 |
| Market | [0.1, 0.2) | 6 | 0.117647 | [0.117647, 0.117647] | 0.166667 | [0.000000, 0.500000] | 1997 |
| Market | [0.2, 0.3) | 518 | 0.255240 | [0.253007, 0.257362] | 0.239382 | [0.203996, 0.275596] | 2000 |
| Market | [0.3, 0.4) | 8507 | 0.372521 | [0.372025, 0.372979] | 0.357235 | [0.347445, 0.367217] | 2000 |
| Market | [0.4, 0.5) | 19801 | 0.433310 | [0.432967, 0.433650] | 0.431039 | [0.424444, 0.438086] | 2000 |
| Market | [0.5, 0.6) | 230 | 0.517088 | [0.516070, 0.518155] | 0.547826 | [0.483087, 0.610247] | 2000 |
| Market | [0.6, 0.7) | 10 | 0.600000 | [0.600000, 0.600000] | 0.600000 | [0.250000, 0.909280] | 2000 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 6 | 0.010000 | [0.010000, 0.010000] | 0.166667 | [0.000000, 0.500000] | 1996 |
| Model A | [0.1, 0.2) | 48 | 0.114583 | [0.114075, 0.115021] | 0.083333 | [0.020000, 0.176503] | 2000 |
| Model A | [0.2, 0.3) | 715 | 0.259249 | [0.257592, 0.260927] | 0.268531 | [0.237380, 0.299734] | 2000 |
| Model A | [0.3, 0.4) | 6990 | 0.357952 | [0.357619, 0.358286] | 0.349642 | [0.338829, 0.361175] | 2000 |
| Model A | [0.4, 0.5) | 21137 | 0.433299 | [0.432990, 0.433600] | 0.430477 | [0.423864, 0.437150] | 2000 |
| Model A | [0.5, 0.6) | 173 | 0.526332 | [0.523648, 0.528989] | 0.514451 | [0.438863, 0.586211] | 2000 |
| Model A | [0.6, 0.7) | 5 | 0.600000 | [0.600000, 0.600000] | 0.400000 | [0.000000, 1.000000] | 1988 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 1 | 0.125000 | [0.125000, 0.125000] | 0.000000 | [0.000000, 0.000000] | 1274 |
| Model B | [0.2, 0.3) | 3 | 0.250000 | [0.250000, 0.250000] | 0.333333 | [0.000000, 1.000000] | 1909 |
| Model B | [0.3, 0.4) | 8592 | 0.376040 | [0.375737, 0.376325] | 0.372207 | [0.362396, 0.382378] | 2000 |
| Model B | [0.4, 0.5) | 20467 | 0.429815 | [0.429538, 0.430086] | 0.421410 | [0.414645, 0.428150] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 3 | 0.625000 | [0.625000, 0.625000] | 0.666667 | [0.000000, 1.000000] | 1894 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 1 | 0.888889 | [0.888889, 0.888889] | 0.000000 | [0.000000, 0.000000] | 1277 |
| Model B | [0.9, 1.0] | 7 | 0.980997 | [0.958490, 0.990000] | 0.714286 | [0.299286, 1.000000] | 1999 |

</details>

## After validation

29,001 matches. 11,801 half-time draws (40.69%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.241749 [0.240915, 0.242602] | 0.676564 [0.674886, 0.678283] |
| League | 0.524033 [0.516992, 0.530799] | 0.241363 [0.240498, 0.242253] | 0.675769 [0.674017, 0.677572] |
| Market | 0.556412 [0.549331, 0.563267] | 0.238893 [0.237788, 0.239940] | 0.670553 [0.668277, 0.672731] |
| Model A | 0.558120 [0.551172, 0.564627] | 0.238716 [0.237593, 0.239815] | 0.670210 [0.667855, 0.672462] |
| Model B | 0.533898 [0.527488, 0.540453] | 0.240545 [0.239528, 0.241587] | 0.674213 [0.672101, 0.676405] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.001708 | [-0.001051, 0.004251] | no difference shown | [-0.001051, 0.004251] | no difference shown | 2000 |
| Model B | AUC | Market | -0.022514 | [-0.029729, -0.015512] | worse | [-0.029729, -0.015512] | worse | 2000 |
| Model A | Brier | Market | -0.000177 | [-0.000372, 0.000022] | no difference shown | [-0.000372, 0.000022] | no difference shown | 2000 |
| Model B | Brier | Market | 0.001652 | [0.001221, 0.002124] | worse | [0.001221, 0.002124] | worse | 2000 |
| Model A | Log loss | Market | -0.000343 | [-0.000775, 0.000129] | no difference shown | [-0.000775, 0.000129] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.003660 | [0.002680, 0.004786] | worse | [0.002680, 0.004786] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 29001 | 0.427239 | [0.427239, 0.427239] | 0.406917 | [0.401192, 0.412780] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 2493 | 0.386150 | [0.386045, 0.386256] | 0.386683 | [0.367033, 0.406891] | 2000 |
| League | [0.4, 0.5) | 26508 | 0.430526 | [0.430302, 0.430747] | 0.408820 | [0.403037, 0.414924] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 2 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1716 |
| Market | [0.1, 0.2) | 6 | 0.117647 | [0.117647, 0.117647] | 0.166667 | [0.000000, 0.558730] | 1993 |
| Market | [0.2, 0.3) | 517 | 0.255209 | [0.252970, 0.257389] | 0.239845 | [0.203285, 0.275522] | 2000 |
| Market | [0.3, 0.4) | 8489 | 0.372511 | [0.372041, 0.372998] | 0.357286 | [0.347226, 0.367587] | 2000 |
| Market | [0.4, 0.5) | 19747 | 0.433311 | [0.432975, 0.433674] | 0.431002 | [0.424126, 0.438408] | 2000 |
| Market | [0.5, 0.6) | 230 | 0.517088 | [0.516154, 0.518145] | 0.547826 | [0.483993, 0.610884] | 2000 |
| Market | [0.6, 0.7) | 10 | 0.600000 | [0.600000, 0.600000] | 0.600000 | [0.285714, 0.900000] | 2000 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 6 | 0.010000 | [0.010000, 0.010000] | 0.166667 | [0.000000, 0.571429] | 1996 |
| Model A | [0.1, 0.2) | 48 | 0.114583 | [0.114055, 0.115056] | 0.083333 | [0.019222, 0.170213] | 2000 |
| Model A | [0.2, 0.3) | 714 | 0.259231 | [0.257532, 0.260935] | 0.268908 | [0.236126, 0.301483] | 2000 |
| Model A | [0.3, 0.4) | 6976 | 0.357949 | [0.357623, 0.358296] | 0.349627 | [0.338638, 0.360523] | 2000 |
| Model A | [0.4, 0.5) | 21079 | 0.433310 | [0.433000, 0.433621] | 0.430476 | [0.423746, 0.437515] | 2000 |
| Model A | [0.5, 0.6) | 173 | 0.526332 | [0.523789, 0.528872] | 0.514451 | [0.444427, 0.586960] | 2000 |
| Model A | [0.6, 0.7) | 5 | 0.600000 | [0.600000, 0.600000] | 0.400000 | [0.000000, 1.000000] | 1987 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 1 | 0.125000 | [0.125000, 0.125000] | 0.000000 | [0.000000, 0.000000] | 1272 |
| Model B | [0.2, 0.3) | 3 | 0.250000 | [0.250000, 0.250000] | 0.333333 | [0.000000, 1.000000] | 1884 |
| Model B | [0.3, 0.4) | 8579 | 0.376036 | [0.375758, 0.376338] | 0.372188 | [0.362157, 0.382104] | 2000 |
| Model B | [0.4, 0.5) | 20407 | 0.429816 | [0.429534, 0.430086] | 0.421424 | [0.415078, 0.428405] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 3 | 0.625000 | [0.625000, 0.625000] | 0.666667 | [0.000000, 1.000000] | 1903 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 1 | 0.888889 | [0.888889, 0.888889] | 0.000000 | [0.000000, 0.000000] | 1249 |
| Model B | [0.9, 1.0] | 7 | 0.980997 | [0.958490, 0.990000] | 0.714286 | [0.333333, 1.000000] | 1999 |

</details>

## Season 2122

551 matches. 215 half-time draws (39.02%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.239316 [0.233506, 0.245390] | 0.671664 [0.659960, 0.683900] |
| League | 0.526557 [0.475291, 0.577276] | 0.239111 [0.233525, 0.245131] | 0.671221 [0.659938, 0.683391] |
| Market | 0.607143 [0.557468, 0.655402] | 0.233335 [0.225292, 0.241702] | 0.659317 [0.642608, 0.676581] |
| Model A | 0.614812 [0.567079, 0.663339] | 0.231980 [0.223484, 0.240749] | 0.656334 [0.638936, 0.674256] |
| Model B | 0.537625 [0.487429, 0.584946] | 0.237762 [0.231054, 0.245097] | 0.668456 [0.654795, 0.683387] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.007669 | [-0.012801, 0.028845] | no difference shown | [-0.012869, 0.028615] | no difference shown | 2000 |
| Model B | AUC | Market | -0.069518 | [-0.121443, -0.018590] | worse | [-0.121443, -0.019182] | worse | 2000 |
| Model A | Brier | Market | -0.001355 | [-0.002946, 0.000245] | no difference shown | [-0.002937, 0.000248] | no difference shown | 2000 |
| Model B | Brier | Market | 0.004427 | [0.001168, 0.007828] | worse | [0.001175, 0.007828] | worse | 2000 |
| Model A | Log loss | Market | -0.002983 | [-0.006417, 0.000414] | no difference shown | [-0.006374, 0.000435] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.009139 | [0.002181, 0.016345] | worse | [0.002255, 0.016345] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 551 | 0.427239 | [0.427239, 0.427239] | 0.390200 | [0.350272, 0.431942] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 38 | 0.388320 | [0.387918, 0.388671] | 0.263158 | [0.125000, 0.405427] | 2000 |
| League | [0.4, 0.5) | 513 | 0.433860 | [0.432289, 0.435586] | 0.399610 | [0.357977, 0.442752] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 19 | 0.268437 | [0.260882, 0.272585] | 0.368421 | [0.153750, 0.600000] | 2000 |
| Market | [0.3, 0.4) | 200 | 0.371257 | [0.368227, 0.374271] | 0.305000 | [0.242424, 0.371731] | 2000 |
| Market | [0.4, 0.5) | 329 | 0.429848 | [0.427630, 0.432353] | 0.437690 | [0.383684, 0.491019] | 2000 |
| Market | [0.5, 0.6) | 3 | 0.513678 | [0.513678, 0.513678] | 1.000000 | [1.000000, 1.000000] | 1900 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 21 | 0.258658 | [0.248096, 0.267368] | 0.333333 | [0.130435, 0.545455] | 2000 |
| Model A | [0.3, 0.4) | 194 | 0.356071 | [0.354090, 0.357941] | 0.278351 | [0.214992, 0.346744] | 2000 |
| Model A | [0.4, 0.5) | 334 | 0.429347 | [0.426979, 0.431898] | 0.461078 | [0.405794, 0.513516] | 2000 |
| Model A | [0.5, 0.6) | 2 | 0.514286 | [0.514286, 0.514286] | 0.000000 | [0.000000, 0.000000] | 1719 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 154 | 0.373844 | [0.371436, 0.376113] | 0.376623 | [0.302628, 0.454036] | 2000 |
| Model B | [0.4, 0.5) | 397 | 0.432693 | [0.430665, 0.434698] | 0.395466 | [0.346773, 0.443909] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## Season 2223

7,798 matches. 3,210 half-time draws (41.16%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.242436 [0.240831, 0.244041] | 0.677950 [0.674716, 0.681183] |
| League | 0.529050 [0.516309, 0.542319] | 0.241902 [0.240232, 0.243639] | 0.676859 [0.673492, 0.680372] |
| Market | 0.553882 [0.541366, 0.566454] | 0.239497 [0.237463, 0.241508] | 0.671725 [0.667538, 0.675849] |
| Model A | 0.557892 [0.545500, 0.570512] | 0.239227 [0.237166, 0.241349] | 0.671090 [0.666881, 0.675494] |
| Model B | 0.543491 [0.530653, 0.555286] | 0.240863 [0.238810, 0.242931] | 0.674998 [0.670688, 0.679288] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.004010 | [-0.001079, 0.009054] | no difference shown | [-0.001079, 0.009054] | no difference shown | 2000 |
| Model B | AUC | Market | -0.010391 | [-0.023425, 0.003443] | no difference shown | [-0.023425, 0.003443] | no difference shown | 2000 |
| Model A | Brier | Market | -0.000269 | [-0.000631, 0.000104] | no difference shown | [-0.000631, 0.000104] | no difference shown | 2000 |
| Model B | Brier | Market | 0.001366 | [0.000496, 0.002255] | worse | [0.000496, 0.002255] | worse | 2000 |
| Model A | Log loss | Market | -0.000634 | [-0.001409, 0.000168] | no difference shown | [-0.001409, 0.000168] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.003273 | [0.001233, 0.005395] | worse | [0.001233, 0.005395] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 7798 | 0.427239 | [0.427239, 0.427239] | 0.411644 | [0.400612, 0.422672] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 666 | 0.386106 | [0.385901, 0.386296] | 0.414414 | [0.376642, 0.452682] | 2000 |
| League | [0.4, 0.5) | 7132 | 0.430896 | [0.430449, 0.431317] | 0.411385 | [0.399885, 0.423196] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 1 | 0.117647 | [0.117647, 0.117647] | 0.000000 | [0.000000, 0.000000] | 1262 |
| Market | [0.2, 0.3) | 129 | 0.253326 | [0.248757, 0.257796] | 0.178295 | [0.113043, 0.247865] | 2000 |
| Market | [0.3, 0.4) | 2010 | 0.371706 | [0.370779, 0.372649] | 0.367662 | [0.345961, 0.389723] | 2000 |
| Market | [0.4, 0.5) | 5595 | 0.435658 | [0.435042, 0.436286] | 0.431814 | [0.418576, 0.444646] | 2000 |
| Market | [0.5, 0.6) | 60 | 0.515528 | [0.514091, 0.517205] | 0.500000 | [0.372873, 0.620797] | 2000 |
| Market | [0.6, 0.7) | 3 | 0.600000 | [0.600000, 0.600000] | 0.666667 | [0.000000, 1.000000] | 1898 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 1 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1267 |
| Model A | [0.1, 0.2) | 7 | 0.115385 | [0.115385, 0.115385] | 0.000000 | [0.000000, 0.000000] | 1997 |
| Model A | [0.2, 0.3) | 169 | 0.257237 | [0.253252, 0.260765] | 0.201183 | [0.139381, 0.263478] | 2000 |
| Model A | [0.3, 0.4) | 1651 | 0.357631 | [0.356967, 0.358305] | 0.354936 | [0.331056, 0.378993] | 2000 |
| Model A | [0.4, 0.5) | 5919 | 0.435424 | [0.434809, 0.435999] | 0.433181 | [0.420546, 0.446010] | 2000 |
| Model A | [0.5, 0.6) | 49 | 0.522898 | [0.518592, 0.527473] | 0.510204 | [0.368421, 0.644479] | 2000 |
| Model A | [0.6, 0.7) | 2 | 0.600000 | [0.600000, 0.600000] | 0.500000 | [0.000000, 1.000000] | 1728 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 1 | 0.125000 | [0.125000, 0.125000] | 0.000000 | [0.000000, 0.000000] | 1235 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 2247 | 0.375560 | [0.374958, 0.376148] | 0.368491 | [0.348374, 0.389214] | 2000 |
| Model B | [0.4, 0.5) | 5545 | 0.429987 | [0.429466, 0.430492] | 0.429035 | [0.416111, 0.442077] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 1 | 0.625000 | [0.625000, 0.625000] | 1.000000 | [1.000000, 1.000000] | 1253 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 1 | 0.888889 | [0.888889, 0.888889] | 0.000000 | [0.000000, 0.000000] | 1248 |
| Model B | [0.9, 1.0] | 3 | 0.968993 | [0.926979, 0.990000] | 0.666667 | [0.000000, 1.000000] | 1908 |

</details>

## Season 2324

7,797 matches. 3,151 half-time draws (40.41%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.241343 [0.239775, 0.242836] | 0.675747 [0.672589, 0.678755] |
| League | 0.520117 [0.506456, 0.533027] | 0.240961 [0.239280, 0.242510] | 0.674958 [0.671554, 0.678085] |
| Market | 0.554565 [0.541084, 0.568174] | 0.238605 [0.236474, 0.240617] | 0.670032 [0.665627, 0.674201] |
| Model A | 0.557270 [0.544039, 0.569977] | 0.238482 [0.236152, 0.240660] | 0.669975 [0.665113, 0.674623] |
| Model B | 0.536824 [0.523525, 0.549813] | 0.239889 [0.237819, 0.241821] | 0.672689 [0.668478, 0.676626] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.002704 | [-0.002219, 0.007648] | no difference shown | [-0.002219, 0.007648] | no difference shown | 2000 |
| Model B | AUC | Market | -0.017742 | [-0.031385, -0.003970] | worse | [-0.031385, -0.003970] | worse | 2000 |
| Model A | Brier | Market | -0.000123 | [-0.000523, 0.000292] | no difference shown | [-0.000523, 0.000292] | no difference shown | 2000 |
| Model B | Brier | Market | 0.001284 | [0.000403, 0.002125] | worse | [0.000403, 0.002125] | worse | 2000 |
| Model A | Log loss | Market | -0.000057 | [-0.001113, 0.001162] | no difference shown | [-0.001113, 0.001162] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.002657 | [0.000800, 0.004484] | worse | [0.000800, 0.004484] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 7797 | 0.427239 | [0.427239, 0.427239] | 0.404130 | [0.393356, 0.414390] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 666 | 0.386106 | [0.385898, 0.386309] | 0.381381 | [0.345291, 0.417146] | 2000 |
| League | [0.4, 0.5) | 7131 | 0.430594 | [0.430166, 0.431024] | 0.406254 | [0.395349, 0.417122] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 1 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1265 |
| Market | [0.1, 0.2) | 4 | 0.117647 | [0.117647, 0.117647] | 0.250000 | [0.000000, 1.000000] | 1957 |
| Market | [0.2, 0.3) | 147 | 0.254569 | [0.250083, 0.258558] | 0.292517 | [0.222973, 0.366018] | 2000 |
| Market | [0.3, 0.4) | 2469 | 0.371871 | [0.371011, 0.372742] | 0.357230 | [0.338413, 0.375660] | 2000 |
| Market | [0.4, 0.5) | 5118 | 0.431865 | [0.431222, 0.432524] | 0.427902 | [0.414159, 0.441009] | 2000 |
| Market | [0.5, 0.6) | 53 | 0.517032 | [0.514930, 0.519343] | 0.622642 | [0.489362, 0.756098] | 2000 |
| Market | [0.6, 0.7) | 5 | 0.600000 | [0.600000, 0.600000] | 0.400000 | [0.000000, 1.000000] | 1992 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 5 | 0.010000 | [0.010000, 0.010000] | 0.200000 | [0.000000, 0.666667] | 1989 |
| Model A | [0.1, 0.2) | 25 | 0.114188 | [0.113374, 0.114910] | 0.080000 | [0.000000, 0.200000] | 2000 |
| Model A | [0.2, 0.3) | 228 | 0.262728 | [0.260063, 0.265307] | 0.324561 | [0.264571, 0.385970] | 2000 |
| Model A | [0.3, 0.4) | 2277 | 0.357923 | [0.357369, 0.358486] | 0.353535 | [0.333778, 0.373410] | 2000 |
| Model A | [0.4, 0.5) | 5213 | 0.431697 | [0.431070, 0.432309] | 0.429887 | [0.417146, 0.442797] | 2000 |
| Model A | [0.5, 0.6) | 46 | 0.527281 | [0.522514, 0.532403] | 0.586957 | [0.434708, 0.730769] | 2000 |
| Model A | [0.6, 0.7) | 3 | 0.600000 | [0.600000, 0.600000] | 0.333333 | [0.000000, 1.000000] | 1911 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 2438 | 0.375832 | [0.375268, 0.376364] | 0.366284 | [0.347545, 0.385677] | 2000 |
| Model B | [0.4, 0.5) | 5356 | 0.429849 | [0.429276, 0.430392] | 0.421210 | [0.408602, 0.434865] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 1 | 0.625000 | [0.625000, 0.625000] | 0.000000 | [0.000000, 0.000000] | 1276 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 2 | 0.990000 | [0.990000, 0.990000] | 1.000000 | [1.000000, 1.000000] | 1694 |

</details>

## Season 2425

7,678 matches. 3,129 half-time draws (40.75%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.241837 [0.240208, 0.243411] | 0.676743 [0.673460, 0.679912] |
| League | 0.517197 [0.504066, 0.530460] | 0.241767 [0.240052, 0.243410] | 0.676591 [0.673125, 0.679903] |
| Market | 0.556085 [0.543257, 0.568761] | 0.239040 [0.237003, 0.241142] | 0.670778 [0.666589, 0.675114] |
| Model A | 0.558764 [0.546385, 0.571549] | 0.238772 [0.236660, 0.240906] | 0.670251 [0.665955, 0.674705] |
| Model B | 0.525971 [0.512639, 0.538422] | 0.241076 [0.239071, 0.243018] | 0.675135 [0.671080, 0.679072] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.002679 | [-0.002387, 0.007788] | no difference shown | [-0.002387, 0.007788] | no difference shown | 2000 |
| Model B | AUC | Market | -0.030114 | [-0.044099, -0.015632] | worse | [-0.044099, -0.015632] | worse | 2000 |
| Model A | Brier | Market | -0.000269 | [-0.000645, 0.000115] | no difference shown | [-0.000645, 0.000115] | no difference shown | 2000 |
| Model B | Brier | Market | 0.002036 | [0.001157, 0.002895] | worse | [0.001157, 0.002895] | worse | 2000 |
| Model A | Log loss | Market | -0.000527 | [-0.001341, 0.000339] | no difference shown | [-0.001341, 0.000339] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.004357 | [0.002528, 0.006163] | worse | [0.002528, 0.006163] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 7678 | 0.427239 | [0.427239, 0.427239] | 0.407528 | [0.396327, 0.418338] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 666 | 0.386106 | [0.385897, 0.386317] | 0.402402 | [0.365187, 0.440681] | 2000 |
| League | [0.4, 0.5) | 7012 | 0.430236 | [0.429806, 0.430677] | 0.408015 | [0.396424, 0.419002] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 1 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1276 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 143 | 0.256640 | [0.252336, 0.260698] | 0.188811 | [0.127812, 0.256579] | 2000 |
| Market | [0.3, 0.4) | 2279 | 0.372569 | [0.371668, 0.373499] | 0.355858 | [0.336608, 0.375439] | 2000 |
| Market | [0.4, 0.5) | 5179 | 0.433203 | [0.432553, 0.433844] | 0.435026 | [0.421366, 0.448175] | 2000 |
| Market | [0.5, 0.6) | 75 | 0.519319 | [0.517165, 0.521421] | 0.493333 | [0.387500, 0.607608] | 2000 |
| Market | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 1.000000 | [1.000000, 1.000000] | 1272 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 10 | 0.114530 | [0.113248, 0.115385] | 0.200000 | [0.000000, 0.500000] | 2000 |
| Model A | [0.2, 0.3) | 207 | 0.256924 | [0.253672, 0.259936] | 0.241546 | [0.183900, 0.298578] | 2000 |
| Model A | [0.3, 0.4) | 1817 | 0.358004 | [0.357318, 0.358651] | 0.348376 | [0.326965, 0.370007] | 2000 |
| Model A | [0.4, 0.5) | 5585 | 0.434049 | [0.433465, 0.434660] | 0.432587 | [0.418880, 0.444763] | 2000 |
| Model A | [0.5, 0.6) | 59 | 0.531726 | [0.526855, 0.536603] | 0.474576 | [0.349188, 0.603448] | 2000 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 3 | 0.250000 | [0.250000, 0.250000] | 0.333333 | [0.000000, 1.000000] | 1909 |
| Model B | [0.3, 0.4) | 2189 | 0.376393 | [0.375839, 0.376926] | 0.383280 | [0.363883, 0.403067] | 2000 |
| Model B | [0.4, 0.5) | 5485 | 0.429790 | [0.429264, 0.430289] | 0.417138 | [0.403828, 0.429797] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 1 | 0.990000 | [0.990000, 0.990000] | 1.000000 | [1.000000, 1.000000] | 1272 |

</details>

## Season 2526

5,250 matches. 2,126 half-time draws (40.50%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.241463 [0.239577, 0.243403] | 0.675988 [0.672190, 0.679897] |
| League | 0.532156 [0.516005, 0.547352] | 0.240839 [0.238790, 0.242925] | 0.674695 [0.670559, 0.678917] |
| Market | 0.556310 [0.540651, 0.571867] | 0.238822 [0.236370, 0.241296] | 0.670493 [0.665444, 0.675629] |
| Model A | 0.552600 [0.537135, 0.568142] | 0.238914 [0.236389, 0.241449] | 0.670615 [0.665421, 0.675869] |
| Model B | 0.525963 [0.509748, 0.541376] | 0.240580 [0.238245, 0.243026] | 0.674594 [0.669585, 0.679759] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | -0.003710 | [-0.009822, 0.002585] | no difference shown | [-0.009935, 0.002581] | no difference shown | 2000 |
| Model B | AUC | Market | -0.030348 | [-0.046776, -0.014349] | worse | [-0.046776, -0.014401] | worse | 2000 |
| Model A | Brier | Market | 0.000093 | [-0.000309, 0.000514] | no difference shown | [-0.000309, 0.000514] | no difference shown | 2000 |
| Model B | Brier | Market | 0.001759 | [0.000792, 0.002768] | worse | [0.000792, 0.002768] | worse | 2000 |
| Model A | Log loss | Market | 0.000122 | [-0.000741, 0.001013] | no difference shown | [-0.000741, 0.001013] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.004100 | [0.001679, 0.006724] | worse | [0.001679, 0.006724] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 5250 | 0.427239 | [0.427239, 0.427239] | 0.404952 | [0.391995, 0.418286] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 463 | 0.386157 | [0.385920, 0.386404] | 0.343413 | [0.301052, 0.388028] | 2000 |
| League | [0.4, 0.5) | 4787 | 0.429966 | [0.429435, 0.430493] | 0.410905 | [0.396978, 0.424609] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 1 | 0.117647 | [0.117647, 0.117647] | 0.000000 | [0.000000, 0.000000] | 1230 |
| Market | [0.2, 0.3) | 80 | 0.253920 | [0.248347, 0.259509] | 0.300000 | [0.204806, 0.404762] | 2000 |
| Market | [0.3, 0.4) | 1549 | 0.374709 | [0.373658, 0.375734] | 0.352485 | [0.328248, 0.376569] | 2000 |
| Market | [0.4, 0.5) | 3580 | 0.432180 | [0.431421, 0.432938] | 0.427933 | [0.413130, 0.443617] | 2000 |
| Market | [0.5, 0.6) | 39 | 0.515537 | [0.513855, 0.517543] | 0.589744 | [0.435870, 0.750000] | 2000 |
| Market | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 1.000000 | [1.000000, 1.000000] | 1289 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 6 | 0.115385 | [0.115385, 0.115385] | 0.000000 | [0.000000, 0.000000] | 1998 |
| Model A | [0.2, 0.3) | 90 | 0.259699 | [0.255188, 0.264040] | 0.300000 | [0.211096, 0.393959] | 2000 |
| Model A | [0.3, 0.4) | 1051 | 0.358779 | [0.357891, 0.359620] | 0.348240 | [0.321119, 0.378058] | 2000 |
| Model A | [0.4, 0.5) | 4086 | 0.431560 | [0.430916, 0.432230] | 0.421929 | [0.406944, 0.436561] | 2000 |
| Model A | [0.5, 0.6) | 17 | 0.516354 | [0.514286, 0.521319] | 0.529412 | [0.285714, 0.777778] | 2000 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 1564 | 0.376776 | [0.376126, 0.377416] | 0.370844 | [0.347107, 0.396323] | 2000 |
| Model B | [0.4, 0.5) | 3684 | 0.429236 | [0.428613, 0.429829] | 0.419381 | [0.403208, 0.434993] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 1 | 0.625000 | [0.625000, 0.625000] | 1.000000 | [1.000000, 1.000000] | 1264 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 1 | 0.990000 | [0.990000, 0.990000] | 0.000000 | [0.000000, 0.000000] | 1235 |

</details>

## League B1

1,135 matches. 436 half-time draws (38.41%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.238434 [0.234203, 0.242665] | 0.669888 [0.661366, 0.678411] |
| League | 0.500000 [0.500000, 0.500000] | 0.238005 [0.233465, 0.242544] | 0.669009 [0.659854, 0.678164] |
| Market | 0.558532 [0.521912, 0.592072] | 0.234988 [0.229143, 0.240987] | 0.662753 [0.650861, 0.675002] |
| Model A | 0.544953 [0.510248, 0.577106] | 0.235240 [0.228944, 0.241571] | 0.663167 [0.650226, 0.676229] |
| Model B | 0.558137 [0.524480, 0.593607] | 0.235665 [0.230220, 0.241052] | 0.664150 [0.653046, 0.675092] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | -0.013579 | [-0.029049, 0.001667] | no difference shown | [-0.029049, 0.001667] | no difference shown | 2000 |
| Model B | AUC | Market | -0.000395 | [-0.037574, 0.038169] | no difference shown | [-0.037574, 0.038169] | no difference shown | 2000 |
| Model A | Brier | Market | 0.000252 | [-0.000660, 0.001172] | no difference shown | [-0.000660, 0.001182] | no difference shown | 2000 |
| Model B | Brier | Market | 0.000677 | [-0.001290, 0.002542] | no difference shown | [-0.001247, 0.002542] | no difference shown | 2000 |
| Model A | Log loss | Market | 0.000414 | [-0.001550, 0.002389] | no difference shown | [-0.001550, 0.002406] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.001396 | [-0.002734, 0.005307] | no difference shown | [-0.002669, 0.005307] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1135 | 0.427239 | [0.427239, 0.427239] | 0.384141 | [0.355066, 0.413216] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1135 | 0.421929 | [0.421929, 0.421929] | 0.384141 | [0.355066, 0.413216] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 8 | 0.263419 | [0.240602, 0.280821] | 0.375000 | [0.000000, 0.750000] | 1996 |
| Market | [0.3, 0.4) | 461 | 0.374675 | [0.372931, 0.376468] | 0.351410 | [0.309041, 0.395977] | 2000 |
| Market | [0.4, 0.5) | 666 | 0.421010 | [0.419923, 0.422043] | 0.406907 | [0.369880, 0.444130] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 17 | 0.265881 | [0.255938, 0.272289] | 0.235294 | [0.050000, 0.461538] | 2000 |
| Model A | [0.3, 0.4) | 420 | 0.359637 | [0.358334, 0.360941] | 0.369048 | [0.324194, 0.415063] | 2000 |
| Model A | [0.4, 0.5) | 698 | 0.420034 | [0.418983, 0.421078] | 0.396848 | [0.360835, 0.433036] | 2000 |
| Model A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 322 | 0.379902 | [0.378773, 0.380937] | 0.335404 | [0.279597, 0.387206] | 2000 |
| Model B | [0.4, 0.5) | 813 | 0.425400 | [0.424165, 0.426598] | 0.403444 | [0.370784, 0.437731] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League D1

1,146 matches. 411 half-time draws (35.86%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.234723 [0.231041, 0.238663] | 0.662413 [0.654995, 0.670348] |
| League | 0.500000 [0.500000, 0.500000] | 0.232380 [0.227686, 0.237402] | 0.657596 [0.648098, 0.667758] |
| Market | 0.562534 [0.527559, 0.596716] | 0.228256 [0.221926, 0.234684] | 0.648559 [0.635103, 0.661986] |
| Model A | 0.560417 [0.526105, 0.594112] | 0.227269 [0.220298, 0.234582] | 0.646491 [0.631326, 0.662290] |
| Model B | 0.557360 [0.523591, 0.592045] | 0.228805 [0.222972, 0.235117] | 0.650021 [0.638141, 0.662974] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | -0.002117 | [-0.013888, 0.009576] | no difference shown | [-0.013888, 0.009576] | no difference shown | 2000 |
| Model B | AUC | Market | -0.005174 | [-0.039225, 0.030260] | no difference shown | [-0.039225, 0.030260] | no difference shown | 2000 |
| Model A | Brier | Market | -0.000987 | [-0.002177, 0.000214] | no difference shown | [-0.002177, 0.000227] | no difference shown | 2000 |
| Model B | Brier | Market | 0.000549 | [-0.001583, 0.002674] | no difference shown | [-0.001580, 0.002674] | no difference shown | 2000 |
| Model A | Log loss | Market | -0.002068 | [-0.004954, 0.001084] | no difference shown | [-0.004954, 0.001092] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.001462 | [-0.003339, 0.006281] | no difference shown | [-0.003286, 0.006281] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1146 | 0.427239 | [0.427239, 0.427239] | 0.358639 | [0.333333, 0.385711] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1146 | 0.407252 | [0.407252, 0.407252] | 0.358639 | [0.333333, 0.385711] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 2 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1723 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 54 | 0.245369 | [0.238468, 0.252700] | 0.240741 | [0.133302, 0.361702] | 2000 |
| Market | [0.3, 0.4) | 575 | 0.369129 | [0.367256, 0.370942] | 0.323478 | [0.287410, 0.364651] | 2000 |
| Market | [0.4, 0.5) | 514 | 0.419915 | [0.418818, 0.421171] | 0.410506 | [0.368816, 0.451057] | 2000 |
| Market | [0.5, 0.6) | 1 | 0.510629 | [0.510629, 0.510629] | 1.000000 | [1.000000, 1.000000] | 1301 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 1 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1276 |
| Model A | [0.1, 0.2) | 9 | 0.113960 | [0.112536, 0.115385] | 0.222222 | [0.000000, 0.571429] | 2000 |
| Model A | [0.2, 0.3) | 93 | 0.257902 | [0.252919, 0.262763] | 0.215054 | [0.130000, 0.302343] | 2000 |
| Model A | [0.3, 0.4) | 548 | 0.355631 | [0.354403, 0.356798] | 0.343066 | [0.305053, 0.384181] | 2000 |
| Model A | [0.4, 0.5) | 495 | 0.418608 | [0.417363, 0.420002] | 0.406061 | [0.364749, 0.447430] | 2000 |
| Model A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 1 | 0.125000 | [0.125000, 0.125000] | 0.000000 | [0.000000, 0.000000] | 1251 |
| Model B | [0.2, 0.3) | 2 | 0.250000 | [0.250000, 0.250000] | 0.500000 | [0.000000, 1.000000] | 1695 |
| Model B | [0.3, 0.4) | 660 | 0.369969 | [0.368595, 0.371267] | 0.342424 | [0.308043, 0.378813] | 2000 |
| Model B | [0.4, 0.5) | 483 | 0.420936 | [0.419377, 0.422440] | 0.380952 | [0.341355, 0.424188] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League D2

1,147 matches. 449 half-time draws (39.15%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.239499 [0.235312, 0.243939] | 0.672032 [0.663599, 0.680977] |
| League | 0.500000 [0.500000, 0.500000] | 0.239747 [0.235751, 0.243985] | 0.672539 [0.664495, 0.681071] |
| Market | 0.521804 [0.489645, 0.555173] | 0.237722 [0.232294, 0.243759] | 0.668354 [0.657296, 0.680665] |
| Model A | 0.538187 [0.505248, 0.569869] | 0.237042 [0.230790, 0.243894] | 0.666907 [0.654030, 0.680906] |
| Model B | 0.501540 [0.469012, 0.535393] | 0.239213 [0.233992, 0.244920] | 0.671414 [0.660829, 0.682993] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.016383 | [-0.002442, 0.034741] | no difference shown | [-0.003243, 0.033793] | no difference shown | 2000 |
| Model B | AUC | Market | -0.020265 | [-0.059364, 0.019848] | no difference shown | [-0.059364, 0.015762] | no difference shown | 2000 |
| Model A | Brier | Market | -0.000680 | [-0.001795, 0.000547] | no difference shown | [-0.001795, 0.000624] | no difference shown | 2000 |
| Model B | Brier | Market | 0.001491 | [-0.000128, 0.003154] | no difference shown | [-0.000066, 0.003154] | no difference shown | 2000 |
| Model A | Log loss | Market | -0.001447 | [-0.003797, 0.001151] | no difference shown | [-0.003797, 0.001299] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.003060 | [-0.000290, 0.006538] | no difference shown | [-0.000215, 0.006538] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1147 | 0.427239 | [0.427239, 0.427239] | 0.391456 | [0.362685, 0.421970] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1147 | 0.430556 | [0.430556, 0.430556] | 0.391456 | [0.362685, 0.421970] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 2 | 0.271137 | [0.271137, 0.271137] | 0.500000 | [0.000000, 1.000000] | 1715 |
| Market | [0.3, 0.4) | 413 | 0.383070 | [0.381484, 0.384629] | 0.372881 | [0.326237, 0.420802] | 2000 |
| Market | [0.4, 0.5) | 732 | 0.417238 | [0.416385, 0.418123] | 0.401639 | [0.365483, 0.438801] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 2 | 0.255192 | [0.238095, 0.272289] | 0.500000 | [0.000000, 1.000000] | 1715 |
| Model A | [0.3, 0.4) | 493 | 0.363111 | [0.362017, 0.364166] | 0.352941 | [0.311057, 0.395961] | 2000 |
| Model A | [0.4, 0.5) | 652 | 0.416784 | [0.415879, 0.417719] | 0.420245 | [0.381652, 0.460228] | 2000 |
| Model A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 397 | 0.380748 | [0.379887, 0.381486] | 0.392947 | [0.345933, 0.442409] | 2000 |
| Model B | [0.4, 0.5) | 750 | 0.423775 | [0.422512, 0.424971] | 0.390667 | [0.356862, 0.425901] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League E0

1,453 matches. 547 half-time draws (37.65%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.237317 [0.233711, 0.241022] | 0.667637 [0.660375, 0.675102] |
| League | 0.500000 [0.500000, 0.500000] | 0.236521 [0.232491, 0.240662] | 0.666006 [0.657875, 0.674364] |
| Market | 0.557766 [0.527054, 0.587291] | 0.232737 [0.226781, 0.238511] | 0.657874 [0.645563, 0.669801] |
| Model A | 0.561308 [0.529718, 0.590978] | 0.232284 [0.225766, 0.238618] | 0.656880 [0.643264, 0.670135] |
| Model B | 0.514552 [0.483601, 0.544516] | 0.235499 [0.230134, 0.240611] | 0.663813 [0.652897, 0.674219] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.003541 | [-0.006568, 0.014364] | no difference shown | [-0.006568, 0.014364] | no difference shown | 2000 |
| Model B | AUC | Market | -0.043215 | [-0.077979, -0.010196] | worse | [-0.077979, -0.010196] | worse | 2000 |
| Model A | Brier | Market | -0.000453 | [-0.001428, 0.000453] | no difference shown | [-0.001428, 0.000458] | no difference shown | 2000 |
| Model B | Brier | Market | 0.002762 | [0.000734, 0.005039] | worse | [0.000734, 0.005039] | worse | 2000 |
| Model A | Log loss | Market | -0.000993 | [-0.003182, 0.001141] | no difference shown | [-0.003182, 0.001142] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.005939 | [0.001533, 0.010872] | worse | [0.001533, 0.010872] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1453 | 0.427239 | [0.427239, 0.427239] | 0.376462 | [0.351686, 0.401927] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1453 | 0.418677 | [0.418677, 0.418677] | 0.376462 | [0.351686, 0.401927] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 56 | 0.252575 | [0.245012, 0.259533] | 0.267857 | [0.155172, 0.387113] | 2000 |
| Market | [0.3, 0.4) | 726 | 0.367698 | [0.366035, 0.369341] | 0.347107 | [0.312496, 0.380890] | 2000 |
| Market | [0.4, 0.5) | 671 | 0.424286 | [0.422971, 0.425659] | 0.417288 | [0.379569, 0.454681] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 9 | 0.115385 | [0.115385, 0.115385] | 0.111111 | [0.000000, 0.375000] | 1999 |
| Model A | [0.2, 0.3) | 74 | 0.259486 | [0.254345, 0.264255] | 0.324324 | [0.214286, 0.432455] | 2000 |
| Model A | [0.3, 0.4) | 663 | 0.355339 | [0.354218, 0.356459] | 0.333333 | [0.298374, 0.368588] | 2000 |
| Model A | [0.4, 0.5) | 707 | 0.422583 | [0.421356, 0.423830] | 0.425743 | [0.388883, 0.462690] | 2000 |
| Model A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 736 | 0.372179 | [0.371119, 0.373224] | 0.379076 | [0.344503, 0.414063] | 2000 |
| Model B | [0.4, 0.5) | 717 | 0.425967 | [0.424457, 0.427452] | 0.373780 | [0.337562, 0.409838] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League E1

2,074 matches. 880 half-time draws (42.43%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.244278 [0.241261, 0.247295] | 0.681660 [0.675583, 0.687737] |
| League | 0.500000 [0.500000, 0.500000] | 0.244273 [0.241208, 0.247338] | 0.681649 [0.675474, 0.687823] |
| Market | 0.536571 [0.511179, 0.561723] | 0.242938 [0.239625, 0.246377] | 0.678853 [0.672116, 0.685878] |
| Model A | 0.536186 [0.512449, 0.560948] | 0.242851 [0.239590, 0.246282] | 0.678666 [0.671993, 0.685613] |
| Model B | 0.513596 [0.487402, 0.538115] | 0.244381 [0.240817, 0.247819] | 0.681872 [0.674662, 0.688814] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | -0.000385 | [-0.011448, 0.010469] | no difference shown | [-0.011448, 0.010469] | no difference shown | 2000 |
| Model B | AUC | Market | -0.022975 | [-0.052845, 0.007675] | no difference shown | [-0.052845, 0.007675] | no difference shown | 2000 |
| Model A | Brier | Market | -0.000087 | [-0.000696, 0.000524] | no difference shown | [-0.000691, 0.000529] | no difference shown | 2000 |
| Model B | Brier | Market | 0.001443 | [0.000022, 0.002928] | worse | [0.000062, 0.002928] | worse | 2000 |
| Model A | Log loss | Market | -0.000187 | [-0.001450, 0.001074] | no difference shown | [-0.001447, 0.001096] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.003019 | [0.000077, 0.006120] | worse | [0.000165, 0.006120] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 2074 | 0.427239 | [0.427239, 0.427239] | 0.424301 | [0.403568, 0.445034] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 2074 | 0.426091 | [0.426091, 0.426091] | 0.424301 | [0.403568, 0.445034] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 6 | 0.263826 | [0.249205, 0.271137] | 0.166667 | [0.000000, 0.500000] | 1993 |
| Market | [0.3, 0.4) | 419 | 0.377457 | [0.375597, 0.379244] | 0.374702 | [0.328764, 0.418321] | 2000 |
| Market | [0.4, 0.5) | 1648 | 0.433280 | [0.432251, 0.434304] | 0.437500 | [0.414206, 0.461026] | 2000 |
| Market | [0.5, 0.6) | 1 | 0.513678 | [0.513678, 0.513678] | 1.000000 | [1.000000, 1.000000] | 1267 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 7 | 0.264508 | [0.245055, 0.272289] | 0.142857 | [0.000000, 0.500000] | 1998 |
| Model A | [0.3, 0.4) | 298 | 0.361451 | [0.359948, 0.363030] | 0.348993 | [0.296052, 0.402641] | 2000 |
| Model A | [0.4, 0.5) | 1767 | 0.432299 | [0.431413, 0.433142] | 0.438031 | [0.415714, 0.461237] | 2000 |
| Model A | [0.5, 0.6) | 2 | 0.514286 | [0.514286, 0.514286] | 0.500000 | [0.000000, 1.000000] | 1745 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 418 | 0.381648 | [0.380847, 0.382440] | 0.409091 | [0.362529, 0.457071] | 2000 |
| Model B | [0.4, 0.5) | 1656 | 0.425850 | [0.424976, 0.426771] | 0.428140 | [0.404587, 0.451789] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League E2

2,049 matches. 823 half-time draws (40.17%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.240983 [0.238001, 0.244252] | 0.675023 [0.669015, 0.681607] |
| League | 0.500000 [0.500000, 0.500000] | 0.240508 [0.237025, 0.244325] | 0.674048 [0.667014, 0.681757] |
| Market | 0.538178 [0.513258, 0.563353] | 0.239596 [0.236047, 0.243506] | 0.672144 [0.664951, 0.680051] |
| Model A | 0.538728 [0.513915, 0.562848] | 0.239498 [0.235896, 0.243343] | 0.671946 [0.664641, 0.679739] |
| Model B | 0.510100 [0.484671, 0.535364] | 0.240954 [0.237275, 0.245085] | 0.675046 [0.667626, 0.683518] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.000550 | [-0.013370, 0.013995] | no difference shown | [-0.013370, 0.013995] | no difference shown | 2000 |
| Model B | AUC | Market | -0.028078 | [-0.057768, 0.003594] | no difference shown | [-0.057768, 0.003594] | no difference shown | 2000 |
| Model A | Brier | Market | -0.000098 | [-0.000731, 0.000546] | no difference shown | [-0.000713, 0.000566] | no difference shown | 2000 |
| Model B | Brier | Market | 0.001357 | [-0.000226, 0.002910] | no difference shown | [-0.000127, 0.002910] | no difference shown | 2000 |
| Model A | Log loss | Market | -0.000198 | [-0.001498, 0.001139] | no difference shown | [-0.001480, 0.001187] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.002901 | [-0.000545, 0.006455] | no difference shown | [-0.000294, 0.006455] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 2049 | 0.427239 | [0.427239, 0.427239] | 0.401659 | [0.381162, 0.424122] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 2049 | 0.415033 | [0.415033, 0.415033] | 0.401659 | [0.381162, 0.424122] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.3, 0.4) | 488 | 0.380235 | [0.378619, 0.381861] | 0.360656 | [0.319907, 0.404616] | 2000 |
| Market | [0.4, 0.5) | 1560 | 0.427318 | [0.426457, 0.428154] | 0.414103 | [0.391051, 0.440204] | 2000 |
| Market | [0.5, 0.6) | 1 | 0.513678 | [0.513678, 0.513678] | 1.000000 | [1.000000, 1.000000] | 1263 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 1 | 0.272289 | [0.272289, 0.272289] | 0.000000 | [0.000000, 0.000000] | 1256 |
| Model A | [0.3, 0.4) | 330 | 0.363823 | [0.362558, 0.365094] | 0.351515 | [0.301770, 0.405414] | 2000 |
| Model A | [0.4, 0.5) | 1718 | 0.426035 | [0.425272, 0.426739] | 0.411525 | [0.389465, 0.436185] | 2000 |
| Model A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 495 | 0.377546 | [0.376365, 0.378727] | 0.373737 | [0.334609, 0.416309] | 2000 |
| Model B | [0.4, 0.5) | 1551 | 0.426284 | [0.425368, 0.427183] | 0.410703 | [0.386771, 0.435983] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 1 | 0.625000 | [0.625000, 0.625000] | 0.000000 | [0.000000, 0.000000] | 1252 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 1 | 0.888889 | [0.888889, 0.888889] | 0.000000 | [0.000000, 0.000000] | 1299 |
| Model B | [0.9, 1.0] | 1 | 0.990000 | [0.990000, 0.990000] | 1.000000 | [1.000000, 1.000000] | 1256 |

</details>

## League E3

2,071 matches. 855 half-time draws (41.28%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.242611 [0.239590, 0.245634] | 0.678302 [0.672216, 0.684391] |
| League | 0.500000 [0.500000, 0.500000] | 0.242585 [0.239524, 0.245647] | 0.678247 [0.672081, 0.684418] |
| Market | 0.515026 [0.488110, 0.540710] | 0.242380 [0.239035, 0.245886] | 0.677805 [0.671038, 0.684916] |
| Model A | 0.523519 [0.499737, 0.547690] | 0.241987 [0.238527, 0.245517] | 0.676967 [0.669915, 0.684149] |
| Model B | 0.520665 [0.494594, 0.544623] | 0.242071 [0.238296, 0.245900] | 0.677119 [0.669499, 0.684993] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.008493 | [-0.005042, 0.021780] | no difference shown | [-0.005933, 0.020885] | no difference shown | 2000 |
| Model B | AUC | Market | 0.005638 | [-0.028322, 0.038952] | no difference shown | [-0.028322, 0.035358] | no difference shown | 2000 |
| Model A | Brier | Market | -0.000394 | [-0.001030, 0.000254] | no difference shown | [-0.000960, 0.000678] | no difference shown | 2000 |
| Model B | Brier | Market | -0.000309 | [-0.001917, 0.001354] | no difference shown | [-0.001549, 0.001354] | no difference shown | 2000 |
| Model A | Log loss | Market | -0.000837 | [-0.002164, 0.000491] | no difference shown | [-0.002003, 0.001347] | no difference shown | 2000 |
| Model B | Log loss | Market | -0.000686 | [-0.004061, 0.002748] | no difference shown | [-0.003357, 0.002748] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 2071 | 0.427239 | [0.427239, 0.427239] | 0.412844 | [0.392081, 0.433619] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 2071 | 0.426287 | [0.426287, 0.426287] | 0.412844 | [0.392081, 0.433619] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 1 | 0.271137 | [0.271137, 0.271137] | 0.000000 | [0.000000, 0.000000] | 1234 |
| Market | [0.3, 0.4) | 361 | 0.382943 | [0.381249, 0.384523] | 0.385042 | [0.335225, 0.438830] | 2000 |
| Market | [0.4, 0.5) | 1707 | 0.430664 | [0.429714, 0.431680] | 0.418864 | [0.395321, 0.442815] | 2000 |
| Market | [0.5, 0.6) | 1 | 0.513678 | [0.513678, 0.513678] | 1.000000 | [1.000000, 1.000000] | 1266 |
| Market | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 0.000000 | [0.000000, 0.000000] | 1253 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 1 | 0.272289 | [0.272289, 0.272289] | 0.000000 | [0.000000, 0.000000] | 1234 |
| Model A | [0.3, 0.4) | 287 | 0.363326 | [0.361907, 0.364711] | 0.351916 | [0.297578, 0.409798] | 2000 |
| Model A | [0.4, 0.5) | 1782 | 0.429460 | [0.428621, 0.430304] | 0.423120 | [0.400561, 0.446499] | 2000 |
| Model A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 0.000000 | [0.000000, 0.000000] | 1253 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 484 | 0.377232 | [0.375787, 0.378576] | 0.394628 | [0.351297, 0.441313] | 2000 |
| Model B | [0.4, 0.5) | 1586 | 0.425204 | [0.424280, 0.426119] | 0.418033 | [0.394685, 0.442760] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 1 | 0.990000 | [0.990000, 0.990000] | 1.000000 | [1.000000, 1.000000] | 1270 |

</details>

## League EC

2,083 matches. 799 half-time draws (38.36%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.238353 [0.235349, 0.241287] | 0.669724 [0.663673, 0.675634] |
| League | 0.500000 [0.500000, 0.500000] | 0.237794 [0.234502, 0.241008] | 0.668579 [0.661940, 0.675064] |
| Market | 0.547201 [0.523327, 0.572495] | 0.235236 [0.231259, 0.239070] | 0.663189 [0.655066, 0.670993] |
| Model A | 0.560641 [0.535820, 0.586715] | 0.234289 [0.229951, 0.238467] | 0.661203 [0.652345, 0.669704] |
| Model B | 0.500684 [0.475834, 0.524707] | 0.238181 [0.234616, 0.241615] | 0.669340 [0.662123, 0.676301] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.013440 | [-0.000678, 0.027934] | no difference shown | [-0.000678, 0.027934] | no difference shown | 2000 |
| Model B | AUC | Market | -0.046517 | [-0.078748, -0.015265] | worse | [-0.078748, -0.015265] | worse | 2000 |
| Model A | Brier | Market | -0.000947 | [-0.001754, -0.000189] | better | [-0.001754, -0.000189] | better | 2000 |
| Model B | Brier | Market | 0.002945 | [0.001587, 0.004350] | worse | [0.001587, 0.004350] | worse | 2000 |
| Model A | Log loss | Market | -0.001986 | [-0.003684, -0.000390] | better | [-0.003684, -0.000390] | better | 2000 |
| Model B | Log loss | Market | 0.006151 | [0.003304, 0.009087] | worse | [0.003304, 0.009087] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 2083 | 0.427239 | [0.427239, 0.427239] | 0.383581 | [0.362938, 0.403745] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 2083 | 0.420282 | [0.420282, 0.420282] | 0.383581 | [0.362938, 0.403745] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 7 | 0.256096 | [0.233102, 0.271150] | 0.142857 | [0.000000, 0.500000] | 1998 |
| Market | [0.3, 0.4) | 639 | 0.378525 | [0.377044, 0.380000] | 0.336463 | [0.299539, 0.370717] | 2000 |
| Market | [0.4, 0.5) | 1437 | 0.420911 | [0.420147, 0.421696] | 0.405706 | [0.381944, 0.431360] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 11 | 0.257434 | [0.242030, 0.272289] | 0.090909 | [0.000000, 0.300000] | 2000 |
| Model A | [0.3, 0.4) | 638 | 0.361661 | [0.360727, 0.362602] | 0.326019 | [0.288133, 0.362154] | 2000 |
| Model A | [0.4, 0.5) | 1434 | 0.420160 | [0.419389, 0.420947] | 0.411437 | [0.386122, 0.437289] | 2000 |
| Model A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 301 | 0.381921 | [0.380667, 0.383094] | 0.375415 | [0.321191, 0.429489] | 2000 |
| Model B | [0.4, 0.5) | 1781 | 0.425828 | [0.424953, 0.426773] | 0.384615 | [0.362872, 0.406905] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 1 | 0.625000 | [0.625000, 0.625000] | 1.000000 | [1.000000, 1.000000] | 1294 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League F1

1,237 matches. 476 half-time draws (38.48%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.238530 [0.234531, 0.242648] | 0.670082 [0.662025, 0.678376] |
| League | 0.500000 [0.500000, 0.500000] | 0.242027 [0.239696, 0.244427] | 0.677168 [0.672494, 0.681979] |
| Market | 0.537583 [0.504198, 0.569969] | 0.235655 [0.230007, 0.241478] | 0.664060 [0.652416, 0.676073] |
| Model A | 0.533826 [0.501265, 0.566284] | 0.235772 [0.229904, 0.241899] | 0.664226 [0.652107, 0.676839] |
| Model B | 0.520339 [0.486433, 0.552743] | 0.237004 [0.231867, 0.242324] | 0.666886 [0.656405, 0.677745] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | -0.003757 | [-0.015923, 0.007999] | no difference shown | [-0.015923, 0.007879] | no difference shown | 2000 |
| Model B | AUC | Market | -0.017244 | [-0.053369, 0.017656] | no difference shown | [-0.053369, 0.016221] | no difference shown | 2000 |
| Model A | Brier | Market | 0.000117 | [-0.000767, 0.001040] | no difference shown | [-0.000767, 0.001089] | no difference shown | 2000 |
| Model B | Brier | Market | 0.001349 | [-0.000726, 0.003524] | no difference shown | [-0.000698, 0.003524] | no difference shown | 2000 |
| Model A | Log loss | Market | 0.000167 | [-0.001740, 0.002176] | no difference shown | [-0.001740, 0.002295] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.002827 | [-0.001466, 0.007467] | no difference shown | [-0.001440, 0.007467] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1237 | 0.427239 | [0.427239, 0.427239] | 0.384802 | [0.357316, 0.413096] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1237 | 0.457589 | [0.457589, 0.457589] | 0.384802 | [0.357316, 0.413096] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 25 | 0.251403 | [0.240068, 0.262359] | 0.240000 | [0.076923, 0.416667] | 2000 |
| Market | [0.3, 0.4) | 495 | 0.370424 | [0.368503, 0.372379] | 0.351515 | [0.308942, 0.396000] | 2000 |
| Market | [0.4, 0.5) | 717 | 0.428061 | [0.426634, 0.429597] | 0.412831 | [0.377777, 0.448035] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 1 | 0.115385 | [0.115385, 0.115385] | 0.000000 | [0.000000, 0.000000] | 1224 |
| Model A | [0.2, 0.3) | 42 | 0.257645 | [0.249889, 0.264689] | 0.285714 | [0.153846, 0.421053] | 2000 |
| Model A | [0.3, 0.4) | 416 | 0.355795 | [0.354432, 0.357201] | 0.360577 | [0.313589, 0.410929] | 2000 |
| Model A | [0.4, 0.5) | 778 | 0.427154 | [0.425822, 0.428525] | 0.403599 | [0.369412, 0.438511] | 2000 |
| Model A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 1 | 0.250000 | [0.250000, 0.250000] | 0.000000 | [0.000000, 0.000000] | 1271 |
| Model B | [0.3, 0.4) | 458 | 0.370790 | [0.369422, 0.372182] | 0.358079 | [0.313851, 0.403995] | 2000 |
| Model B | [0.4, 0.5) | 778 | 0.432868 | [0.431462, 0.434243] | 0.401028 | [0.366533, 0.435763] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League F2

1,307 matches. 596 half-time draws (45.60%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.248892 [0.244992, 0.252680] | 0.690953 [0.683098, 0.698584] |
| League | 0.500000 [0.500000, 0.500000] | 0.248123 [0.246173, 0.250016] | 0.689388 [0.685482, 0.693182] |
| Market | 0.519912 [0.488193, 0.551549] | 0.248422 [0.244695, 0.252145] | 0.690025 [0.682477, 0.697565] |
| Model A | 0.511573 [0.480035, 0.542174] | 0.248551 [0.245016, 0.252038] | 0.690301 [0.683141, 0.697355] |
| Model B | 0.521110 [0.491421, 0.550973] | 0.248257 [0.244507, 0.251872] | 0.689661 [0.682051, 0.696964] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | -0.008340 | [-0.021523, 0.004787] | no difference shown | [-0.023783, 0.004044] | no difference shown | 2000 |
| Model B | AUC | Market | 0.001198 | [-0.035622, 0.036520] | no difference shown | [-0.035687, 0.034292] | no difference shown | 2000 |
| Model A | Brier | League | 0.000429 | [-0.001515, 0.002394] | no difference shown | [-0.000296, 0.002401] | no difference shown | 2000 |
| Model B | Brier | League | 0.000134 | [-0.001871, 0.002067] | no difference shown | [-0.001003, 0.002190] | no difference shown | 2000 |
| Model A | Log loss | League | 0.000913 | [-0.003069, 0.004936] | no difference shown | [-0.000595, 0.004965] | no difference shown | 2000 |
| Model B | Log loss | League | 0.000272 | [-0.003821, 0.004228] | no difference shown | [-0.002042, 0.004461] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1307 | 0.427239 | [0.427239, 0.427239] | 0.456006 | [0.429208, 0.482039] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1307 | 0.463626 | [0.463626, 0.463626] | 0.456006 | [0.429208, 0.482039] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.3, 0.4) | 142 | 0.380413 | [0.377422, 0.383291] | 0.429577 | [0.346772, 0.511111] | 2000 |
| Market | [0.4, 0.5) | 1151 | 0.443939 | [0.442476, 0.445434] | 0.459600 | [0.431660, 0.488628] | 2000 |
| Market | [0.5, 0.6) | 14 | 0.516486 | [0.513678, 0.520698] | 0.428571 | [0.153846, 0.692308] | 2000 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.3, 0.4) | 71 | 0.361466 | [0.358460, 0.364503] | 0.450704 | [0.341463, 0.567183] | 2000 |
| Model A | [0.4, 0.5) | 1221 | 0.446314 | [0.445052, 0.447570] | 0.454545 | [0.427168, 0.482515] | 2000 |
| Model A | [0.5, 0.6) | 15 | 0.521319 | [0.514286, 0.529356] | 0.600000 | [0.312500, 0.857143] | 2000 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 118 | 0.383759 | [0.382463, 0.384976] | 0.381356 | [0.293637, 0.470588] | 2000 |
| Model B | [0.4, 0.5) | 1189 | 0.440728 | [0.439768, 0.441750] | 0.463415 | [0.434564, 0.491121] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League G1

892 matches. 364 half-time draws (40.81%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.241917 [0.237181, 0.246648] | 0.676903 [0.667365, 0.686433] |
| League | 0.500000 [0.500000, 0.500000] | 0.244006 [0.241249, 0.246760] | 0.681134 [0.675607, 0.686657] |
| Market | 0.568143 [0.532002, 0.605930] | 0.237475 [0.230500, 0.244050] | 0.667150 [0.652830, 0.680741] |
| Model A | 0.571171 [0.533703, 0.608795] | 0.237102 [0.230770, 0.243315] | 0.666168 [0.652787, 0.679197] |
| Model B | 0.534408 [0.497943, 0.569868] | 0.240788 [0.235915, 0.245326] | 0.674529 [0.664667, 0.683736] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.003028 | [-0.009686, 0.014958] | no difference shown | [-0.009686, 0.014958] | no difference shown | 2000 |
| Model B | AUC | Market | -0.033734 | [-0.072523, 0.005342] | no difference shown | [-0.072523, 0.005342] | no difference shown | 2000 |
| Model A | Brier | Market | -0.000373 | [-0.001512, 0.000849] | no difference shown | [-0.001487, 0.000858] | no difference shown | 2000 |
| Model B | Brier | Market | 0.003314 | [-0.000185, 0.006704] | no difference shown | [-0.000111, 0.006704] | no difference shown | 2000 |
| Model A | Log loss | Market | -0.000982 | [-0.003500, 0.001564] | no difference shown | [-0.003456, 0.001599] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.007379 | [-0.000107, 0.014621] | no difference shown | [-0.000046, 0.014621] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 892 | 0.427239 | [0.427239, 0.427239] | 0.408072 | [0.375533, 0.440583] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 892 | 0.457637 | [0.457637, 0.457637] | 0.408072 | [0.375533, 0.440583] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 1 | 0.117647 | [0.117647, 0.117647] | 0.000000 | [0.000000, 0.000000] | 1268 |
| Market | [0.2, 0.3) | 47 | 0.261277 | [0.254901, 0.267160] | 0.212766 | [0.097561, 0.333511] | 2000 |
| Market | [0.3, 0.4) | 295 | 0.359762 | [0.357354, 0.362209] | 0.349153 | [0.295082, 0.402992] | 2000 |
| Market | [0.4, 0.5) | 541 | 0.448165 | [0.446042, 0.450184] | 0.452865 | [0.410908, 0.495257] | 2000 |
| Market | [0.5, 0.6) | 6 | 0.516954 | [0.513678, 0.523506] | 0.833333 | [0.500000, 1.000000] | 1992 |
| Market | [0.6, 0.7) | 2 | 0.600000 | [0.600000, 0.600000] | 0.500000 | [0.000000, 1.000000] | 1725 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 1 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1280 |
| Model A | [0.1, 0.2) | 2 | 0.115385 | [0.115385, 0.115385] | 0.000000 | [0.000000, 0.000000] | 1723 |
| Model A | [0.2, 0.3) | 46 | 0.264441 | [0.258356, 0.269730] | 0.217391 | [0.100000, 0.340426] | 2000 |
| Model A | [0.3, 0.4) | 191 | 0.352189 | [0.350173, 0.354130] | 0.345550 | [0.279175, 0.411175] | 2000 |
| Model A | [0.4, 0.5) | 647 | 0.443995 | [0.442193, 0.445733] | 0.443586 | [0.405236, 0.483395] | 2000 |
| Model A | [0.5, 0.6) | 4 | 0.523077 | [0.514286, 0.549451] | 0.000000 | [0.000000, 0.000000] | 1966 |
| Model A | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 1.000000 | [1.000000, 1.000000] | 1241 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 153 | 0.377973 | [0.376178, 0.379642] | 0.326797 | [0.251425, 0.401429] | 2000 |
| Model B | [0.4, 0.5) | 739 | 0.442958 | [0.441741, 0.444106] | 0.424899 | [0.389321, 0.460598] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League I1

1,439 matches. 612 half-time draws (42.53%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.244423 [0.240681, 0.248167] | 0.681951 [0.674415, 0.689493] |
| League | 0.500000 [0.500000, 0.500000] | 0.244459 [0.240942, 0.247979] | 0.682025 [0.674946, 0.689108] |
| Market | 0.558133 [0.529114, 0.588798] | 0.241959 [0.237158, 0.246723] | 0.676879 [0.667073, 0.686596] |
| Model A | 0.566914 [0.537937, 0.596028] | 0.241752 [0.237171, 0.246330] | 0.676496 [0.667068, 0.685872] |
| Model B | 0.534143 [0.504246, 0.563739] | 0.243982 [0.238971, 0.249118] | 0.681093 [0.670795, 0.691573] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.008781 | [-0.001784, 0.019431] | no difference shown | [-0.001784, 0.019431] | no difference shown | 2000 |
| Model B | AUC | Market | -0.023990 | [-0.054714, 0.006644] | no difference shown | [-0.054714, 0.006644] | no difference shown | 2000 |
| Model A | Brier | Market | -0.000207 | [-0.001122, 0.000706] | no difference shown | [-0.001116, 0.000727] | no difference shown | 2000 |
| Model B | Brier | Market | 0.002024 | [-0.000254, 0.004328] | no difference shown | [-0.000234, 0.004328] | no difference shown | 2000 |
| Model A | Log loss | Market | -0.000382 | [-0.002308, 0.001523] | no difference shown | [-0.002276, 0.001555] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.004214 | [-0.000541, 0.009095] | no difference shown | [-0.000430, 0.009095] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1439 | 0.427239 | [0.427239, 0.427239] | 0.425295 | [0.399583, 0.451025] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1439 | 0.431606 | [0.431606, 0.431606] | 0.425295 | [0.399583, 0.451025] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 17 | 0.272852 | [0.271137, 0.275424] | 0.235294 | [0.047619, 0.461538] | 2000 |
| Market | [0.3, 0.4) | 483 | 0.369647 | [0.367692, 0.371439] | 0.387164 | [0.344152, 0.428873] | 2000 |
| Market | [0.4, 0.5) | 919 | 0.440920 | [0.439198, 0.442669] | 0.445049 | [0.413138, 0.478601] | 2000 |
| Market | [0.5, 0.6) | 19 | 0.515914 | [0.513487, 0.519039] | 0.578947 | [0.347826, 0.812500] | 2000 |
| Market | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 1.000000 | [1.000000, 1.000000] | 1268 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 25 | 0.268743 | [0.262956, 0.272289] | 0.320000 | [0.142857, 0.520043] | 2000 |
| Model A | [0.3, 0.4) | 311 | 0.356402 | [0.354862, 0.357963] | 0.369775 | [0.319079, 0.421432] | 2000 |
| Model A | [0.4, 0.5) | 1098 | 0.440143 | [0.438732, 0.441580] | 0.443534 | [0.414674, 0.473922] | 2000 |
| Model A | [0.5, 0.6) | 5 | 0.528352 | [0.514286, 0.549451] | 0.400000 | [0.000000, 1.000000] | 1987 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 601 | 0.372606 | [0.371369, 0.373858] | 0.396007 | [0.358107, 0.435076] | 2000 |
| Model B | [0.4, 0.5) | 838 | 0.427009 | [0.425698, 0.428338] | 0.446301 | [0.413270, 0.479342] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League I2

1,414 matches. 632 half-time draws (44.70%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.247576 [0.243768, 0.251589] | 0.688302 [0.680631, 0.696386] |
| League | 0.500000 [0.500000, 0.500000] | 0.247353 [0.245251, 0.249568] | 0.687844 [0.683631, 0.692285] |
| Market | 0.546286 [0.516979, 0.576564] | 0.245467 [0.242252, 0.248775] | 0.684003 [0.677529, 0.690668] |
| Model A | 0.542450 [0.513987, 0.572889] | 0.245500 [0.242682, 0.248346] | 0.684067 [0.678392, 0.689789] |
| Model B | 0.530031 [0.500980, 0.560027] | 0.246520 [0.242929, 0.250261] | 0.686148 [0.678914, 0.693743] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | -0.003835 | [-0.017484, 0.009838] | no difference shown | [-0.017484, 0.009838] | no difference shown | 2000 |
| Model B | AUC | Market | -0.016255 | [-0.052026, 0.018778] | no difference shown | [-0.052026, 0.018778] | no difference shown | 2000 |
| Model A | Brier | Market | 0.000033 | [-0.000822, 0.000846] | no difference shown | [-0.000772, 0.000860] | no difference shown | 2000 |
| Model B | Brier | Market | 0.001053 | [-0.000826, 0.003008] | no difference shown | [-0.000722, 0.003008] | no difference shown | 2000 |
| Model A | Log loss | Market | 0.000064 | [-0.001675, 0.001719] | no difference shown | [-0.001577, 0.001737] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.002144 | [-0.001654, 0.006117] | no difference shown | [-0.001464, 0.006117] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1414 | 0.427239 | [0.427239, 0.427239] | 0.446959 | [0.420792, 0.474540] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1414 | 0.459838 | [0.459838, 0.459838] | 0.446959 | [0.420792, 0.474540] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.3, 0.4) | 105 | 0.383548 | [0.380094, 0.386627] | 0.333333 | [0.245283, 0.430108] | 2000 |
| Market | [0.4, 0.5) | 1269 | 0.450364 | [0.448918, 0.451760] | 0.455477 | [0.428127, 0.483670] | 2000 |
| Market | [0.5, 0.6) | 39 | 0.518072 | [0.515601, 0.520919] | 0.461538 | [0.311092, 0.621622] | 2000 |
| Market | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 1.000000 | [1.000000, 1.000000] | 1231 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.3, 0.4) | 37 | 0.362053 | [0.357855, 0.366201] | 0.297297 | [0.156250, 0.450000] | 2000 |
| Model A | [0.4, 0.5) | 1352 | 0.453215 | [0.452036, 0.454328] | 0.448225 | [0.421437, 0.475980] | 2000 |
| Model A | [0.5, 0.6) | 25 | 0.526013 | [0.519560, 0.533221] | 0.600000 | [0.409049, 0.800000] | 2000 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 117 | 0.383550 | [0.382409, 0.384696] | 0.401709 | [0.312487, 0.490027] | 2000 |
| Model B | [0.4, 0.5) | 1297 | 0.438253 | [0.437294, 0.439258] | 0.451041 | [0.423462, 0.479731] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League N1

1,167 matches. 444 half-time draws (38.05%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.237899 [0.233909, 0.242014] | 0.668810 [0.660772, 0.677099] |
| League | 0.500000 [0.500000, 0.500000] | 0.235780 [0.229680, 0.242071] | 0.664436 [0.652028, 0.677231] |
| Market | 0.568010 [0.535054, 0.600960] | 0.232000 [0.225169, 0.238962] | 0.655976 [0.641720, 0.670714] |
| Model A | 0.568367 [0.535766, 0.601801] | 0.231615 [0.223913, 0.239329] | 0.654674 [0.638273, 0.671333] |
| Model B | 0.548618 [0.515678, 0.580518] | 0.234427 [0.228511, 0.240607] | 0.661531 [0.649427, 0.674074] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.000357 | [-0.011507, 0.012264] | no difference shown | [-0.011507, 0.012264] | no difference shown | 2000 |
| Model B | AUC | Market | -0.019392 | [-0.053702, 0.014877] | no difference shown | [-0.053702, 0.014877] | no difference shown | 2000 |
| Model A | Brier | Market | -0.000385 | [-0.001692, 0.000954] | no difference shown | [-0.001692, 0.000954] | no difference shown | 2000 |
| Model B | Brier | Market | 0.002427 | [0.000174, 0.004680] | worse | [0.000174, 0.004680] | worse | 2000 |
| Model A | Log loss | Market | -0.001302 | [-0.004413, 0.001892] | no difference shown | [-0.004413, 0.001892] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.005555 | [0.000401, 0.010576] | worse | [0.000401, 0.010576] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1167 | 0.427239 | [0.427239, 0.427239] | 0.380463 | [0.353042, 0.408740] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 1167 | 0.388768 | [0.388768, 0.388768] | 0.380463 | [0.353042, 0.408740] | 2000 |
| League | [0.4, 0.5) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 2 | 0.117647 | [0.117647, 0.117647] | 0.000000 | [0.000000, 0.000000] | 1718 |
| Market | [0.2, 0.3) | 83 | 0.249400 | [0.243469, 0.255278] | 0.204819 | [0.114567, 0.291678] | 2000 |
| Market | [0.3, 0.4) | 607 | 0.367094 | [0.365251, 0.368982] | 0.355848 | [0.318027, 0.394090] | 2000 |
| Market | [0.4, 0.5) | 475 | 0.420294 | [0.419066, 0.421518] | 0.444211 | [0.401202, 0.486502] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 20 | 0.114316 | [0.113485, 0.115100] | 0.050000 | [0.000000, 0.166667] | 2000 |
| Model A | [0.2, 0.3) | 112 | 0.252407 | [0.247656, 0.257141] | 0.267857 | [0.185824, 0.351852] | 2000 |
| Model A | [0.3, 0.4) | 559 | 0.354788 | [0.353705, 0.355942] | 0.364937 | [0.325534, 0.405025] | 2000 |
| Model A | [0.4, 0.5) | 476 | 0.417605 | [0.416419, 0.418871] | 0.439076 | [0.395109, 0.482603] | 2000 |
| Model A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 674 | 0.376157 | [0.375203, 0.377134] | 0.351632 | [0.316030, 0.388243] | 2000 |
| Model B | [0.4, 0.5) | 493 | 0.416695 | [0.415310, 0.418111] | 0.419878 | [0.376178, 0.464507] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League P1

1,148 matches. 472 half-time draws (41.11%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.242365 [0.238308, 0.246421] | 0.677805 [0.669634, 0.685976] |
| League | 0.500000 [0.500000, 0.500000] | 0.242180 [0.237707, 0.246653] | 0.677427 [0.668403, 0.686451] |
| Market | 0.589469 [0.556350, 0.620750] | 0.236341 [0.230454, 0.241877] | 0.665003 [0.652505, 0.676675] |
| Model A | 0.592531 [0.559106, 0.624949] | 0.236525 [0.230643, 0.242123] | 0.665442 [0.653095, 0.677169] |
| Model B | 0.557920 [0.525306, 0.590774] | 0.239684 [0.234581, 0.244896] | 0.672205 [0.661814, 0.682826] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.003062 | [-0.006692, 0.012853] | no difference shown | [-0.006692, 0.012853] | no difference shown | 2000 |
| Model B | AUC | Market | -0.031549 | [-0.062151, 0.001199] | no difference shown | [-0.062151, 0.001199] | no difference shown | 2000 |
| Model A | Brier | Market | 0.000183 | [-0.000762, 0.001154] | no difference shown | [-0.000762, 0.001154] | no difference shown | 2000 |
| Model B | Brier | Market | 0.003343 | [0.000663, 0.005890] | worse | [0.000663, 0.005890] | worse | 2000 |
| Model A | Log loss | Market | 0.000439 | [-0.001652, 0.002592] | no difference shown | [-0.001652, 0.002604] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.007202 | [0.001350, 0.012630] | worse | [0.001350, 0.012630] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1148 | 0.427239 | [0.427239, 0.427239] | 0.411150 | [0.383275, 0.439024] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1148 | 0.419769 | [0.419769, 0.419769] | 0.411150 | [0.383275, 0.439024] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 73 | 0.255426 | [0.249403, 0.261164] | 0.260274 | [0.164179, 0.362108] | 2000 |
| Market | [0.3, 0.4) | 371 | 0.358278 | [0.355944, 0.360725] | 0.328841 | [0.284931, 0.376927] | 2000 |
| Market | [0.4, 0.5) | 700 | 0.443926 | [0.442203, 0.445580] | 0.470000 | [0.433960, 0.507003] | 2000 |
| Market | [0.5, 0.6) | 4 | 0.513678 | [0.513678, 0.513678] | 0.500000 | [0.000000, 1.000000] | 1956 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 5 | 0.114530 | [0.112536, 0.115385] | 0.000000 | [0.000000, 0.000000] | 1979 |
| Model A | [0.2, 0.3) | 82 | 0.262820 | [0.258390, 0.267102] | 0.317073 | [0.219504, 0.417722] | 2000 |
| Model A | [0.3, 0.4) | 274 | 0.349651 | [0.347973, 0.351502] | 0.313869 | [0.262161, 0.370382] | 2000 |
| Model A | [0.4, 0.5) | 786 | 0.442702 | [0.441182, 0.444223] | 0.456743 | [0.423515, 0.490300] | 2000 |
| Model A | [0.5, 0.6) | 1 | 0.514286 | [0.514286, 0.514286] | 1.000000 | [1.000000, 1.000000] | 1253 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 409 | 0.374586 | [0.373207, 0.375891] | 0.344743 | [0.298730, 0.390977] | 2000 |
| Model B | [0.4, 0.5) | 739 | 0.430830 | [0.429456, 0.432211] | 0.447903 | [0.413015, 0.483471] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League SC0

871 matches. 309 half-time draws (35.48%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.234159 [0.229815, 0.238503] | 0.661277 [0.652527, 0.670027] |
| League | 0.500000 [0.500000, 0.500000] | 0.231050 [0.225143, 0.236957] | 0.654873 [0.642901, 0.666844] |
| Market | 0.557584 [0.520700, 0.596531] | 0.229000 [0.221898, 0.235948] | 0.650462 [0.635593, 0.665175] |
| Model A | 0.555131 [0.519392, 0.594102] | 0.229235 [0.221943, 0.236451] | 0.653325 [0.636367, 0.670347] |
| Model B | 0.519371 [0.481561, 0.558457] | 0.232614 [0.226376, 0.239117] | 0.663197 [0.647005, 0.682165] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | -0.002453 | [-0.013987, 0.008957] | no difference shown | [-0.013987, 0.008957] | no difference shown | 2000 |
| Model B | AUC | Market | -0.038213 | [-0.078850, 0.001339] | no difference shown | [-0.078850, 0.001157] | no difference shown | 2000 |
| Model A | Brier | Market | 0.000235 | [-0.000941, 0.001369] | no difference shown | [-0.000927, 0.001980] | no difference shown | 2000 |
| Model B | Brier | Market | 0.003614 | [-0.000288, 0.007875] | no difference shown | [0.000105, 0.007910] | worse | 2000 |
| Model A | Log loss | Market | 0.002863 | [-0.001880, 0.009156] | no difference shown | [-0.001864, 0.010854] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.012735 | [-0.000337, 0.028645] | no difference shown | [0.000394, 0.028680] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 871 | 0.427239 | [0.427239, 0.427239] | 0.354765 | [0.324914, 0.384615] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 871 | 0.401062 | [0.401062, 0.401062] | 0.354765 | [0.324914, 0.384615] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 1 | 0.117647 | [0.117647, 0.117647] | 1.000000 | [1.000000, 1.000000] | 1286 |
| Market | [0.2, 0.3) | 65 | 0.254127 | [0.247782, 0.260188] | 0.215385 | [0.119403, 0.313474] | 2000 |
| Market | [0.3, 0.4) | 274 | 0.360169 | [0.357290, 0.362952] | 0.328467 | [0.272401, 0.382902] | 2000 |
| Market | [0.4, 0.5) | 529 | 0.433103 | [0.431270, 0.435071] | 0.385633 | [0.347085, 0.428006] | 2000 |
| Market | [0.5, 0.6) | 2 | 0.513678 | [0.513678, 0.513678] | 0.000000 | [0.000000, 0.000000] | 1734 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 1 | 0.010000 | [0.010000, 0.010000] | 1.000000 | [1.000000, 1.000000] | 1286 |
| Model A | [0.1, 0.2) | 1 | 0.115385 | [0.115385, 0.115385] | 0.000000 | [0.000000, 0.000000] | 1241 |
| Model A | [0.2, 0.3) | 86 | 0.254865 | [0.249563, 0.259980] | 0.244186 | [0.154619, 0.329551] | 2000 |
| Model A | [0.3, 0.4) | 204 | 0.351627 | [0.349692, 0.353722] | 0.333333 | [0.269370, 0.398964] | 2000 |
| Model A | [0.4, 0.5) | 578 | 0.431923 | [0.430363, 0.433574] | 0.378893 | [0.342293, 0.418979] | 2000 |
| Model A | [0.5, 0.6) | 1 | 0.514286 | [0.514286, 0.514286] | 0.000000 | [0.000000, 0.000000] | 1247 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 341 | 0.373889 | [0.372379, 0.375423] | 0.331378 | [0.280109, 0.379316] | 2000 |
| Model B | [0.4, 0.5) | 525 | 0.430367 | [0.428468, 0.432162] | 0.367619 | [0.327477, 0.409367] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 1 | 0.625000 | [0.625000, 0.625000] | 1.000000 | [1.000000, 1.000000] | 1232 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 4 | 0.974245 | [0.926979, 0.990000] | 0.500000 | [0.000000, 1.000000] | 1956 |

</details>

## League SC1

665 matches. 262 half-time draws (39.40%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.239867 [0.234609, 0.245337] | 0.672774 [0.662184, 0.683793] |
| League | 0.500000 [0.500000, 0.500000] | 0.238806 [0.231630, 0.246273] | 0.670591 [0.656047, 0.685726] |
| Market | 0.496008 [0.452397, 0.539469] | 0.240581 [0.233926, 0.247362] | 0.674258 [0.660701, 0.687976] |
| Model A | 0.503253 [0.458837, 0.544990] | 0.240266 [0.233553, 0.247141] | 0.673646 [0.659965, 0.687671] |
| Model B | 0.555613 [0.510161, 0.598962] | 0.236818 [0.230327, 0.243633] | 0.666226 [0.652922, 0.680053] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Constant, League | 0.003253 | [-0.041163, 0.044990] | no difference shown | [-0.041163, 0.023390] | no difference shown | 2000 |
| Model B | AUC | Constant, League | 0.055613 | [0.010161, 0.098962] | better | [0.004274, 0.093372] | better | 2000 |
| Model A | Brier | League | 0.001461 | [-0.001332, 0.004143] | no difference shown | [-0.000752, 0.004163] | no difference shown | 2000 |
| Model B | Brier | League | -0.001988 | [-0.004550, 0.000383] | no difference shown | [-0.004312, 0.000411] | no difference shown | 2000 |
| Model A | Log loss | League | 0.003054 | [-0.002748, 0.008596] | no difference shown | [-0.001522, 0.008648] | no difference shown | 2000 |
| Model B | Log loss | League | -0.004365 | [-0.009934, 0.000652] | no difference shown | [-0.009492, 0.000697] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 665 | 0.427239 | [0.427239, 0.427239] | 0.393985 | [0.357857, 0.431579] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 665 | 0.400692 | [0.400692, 0.400692] | 0.393985 | [0.357857, 0.431579] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 1 | 0.271137 | [0.271137, 0.271137] | 0.000000 | [0.000000, 0.000000] | 1294 |
| Market | [0.3, 0.4) | 175 | 0.380026 | [0.377138, 0.382547] | 0.411429 | [0.340201, 0.488382] | 2000 |
| Market | [0.4, 0.5) | 487 | 0.428441 | [0.426587, 0.430370] | 0.388090 | [0.344464, 0.431826] | 2000 |
| Market | [0.5, 0.6) | 2 | 0.523506 | [0.513678, 0.533333] | 0.500000 | [0.000000, 1.000000] | 1738 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 1 | 0.272289 | [0.272289, 0.272289] | 0.000000 | [0.000000, 0.000000] | 1294 |
| Model A | [0.3, 0.4) | 136 | 0.362163 | [0.360133, 0.364196] | 0.397059 | [0.314286, 0.479452] | 2000 |
| Model A | [0.4, 0.5) | 525 | 0.429043 | [0.427299, 0.430798] | 0.394286 | [0.352710, 0.435363] | 2000 |
| Model A | [0.5, 0.6) | 3 | 0.526007 | [0.514286, 0.549451] | 0.333333 | [0.000000, 1.000000] | 1909 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 209 | 0.380849 | [0.379680, 0.381950] | 0.349282 | [0.289331, 0.415733] | 2000 |
| Model B | [0.4, 0.5) | 455 | 0.427033 | [0.425305, 0.428780] | 0.413187 | [0.366665, 0.458774] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 1 | 0.990000 | [0.990000, 0.990000] | 1.000000 | [1.000000, 1.000000] | 1284 |

</details>

## League SC2

671 matches. 269 half-time draws (40.09%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.240872 [0.235667, 0.246294] | 0.674799 [0.664315, 0.685720] |
| League | 0.500000 [0.500000, 0.500000] | 0.240419 [0.232219, 0.248961] | 0.673879 [0.657182, 0.691272] |
| Market | 0.501776 [0.457838, 0.544981] | 0.240841 [0.233333, 0.248771] | 0.674596 [0.659131, 0.690952] |
| Model A | 0.498812 [0.455915, 0.540977] | 0.241531 [0.233401, 0.249962] | 0.675763 [0.659013, 0.693316] |
| Model B | 0.478791 [0.434989, 0.523920] | 0.242059 [0.234076, 0.249895] | 0.677285 [0.661025, 0.693254] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | -0.002964 | [-0.028231, 0.022976] | no difference shown | [-0.044085, 0.017539] | no difference shown | 2000 |
| Model B | AUC | Market | -0.022985 | [-0.078700, 0.031412] | no difference shown | [-0.079486, 0.014055] | no difference shown | 2000 |
| Model A | Brier | League | 0.001112 | [-0.001701, 0.003984] | no difference shown | [-0.000544, 0.004721] | no difference shown | 2000 |
| Model B | Brier | League | 0.001640 | [-0.000352, 0.003545] | no difference shown | [0.000342, 0.004266] | worse | 2000 |
| Model A | Log loss | League | 0.001884 | [-0.004560, 0.008449] | no difference shown | [-0.001722, 0.010099] | no difference shown | 2000 |
| Model B | Log loss | League | 0.003406 | [-0.000731, 0.007371] | no difference shown | [0.000802, 0.009017] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 671 | 0.427239 | [0.427239, 0.427239] | 0.400894 | [0.365127, 0.438152] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 671 | 0.385366 | [0.385366, 0.385366] | 0.400894 | [0.365127, 0.438152] | 2000 |
| League | [0.4, 0.5) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 2 | 0.117647 | [0.117647, 0.117647] | 0.000000 | [0.000000, 0.000000] | 1700 |
| Market | [0.2, 0.3) | 10 | 0.258845 | [0.240407, 0.271137] | 0.500000 | [0.166667, 0.833333] | 2000 |
| Market | [0.3, 0.4) | 244 | 0.377722 | [0.375043, 0.380193] | 0.409836 | [0.348737, 0.471870] | 2000 |
| Market | [0.4, 0.5) | 415 | 0.416839 | [0.416036, 0.417649] | 0.395181 | [0.348441, 0.441320] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 3 | 0.010000 | [0.010000, 0.010000] | 0.000000 | [0.000000, 0.000000] | 1901 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 17 | 0.261858 | [0.251833, 0.270013] | 0.470588 | [0.222222, 0.714286] | 2000 |
| Model A | [0.3, 0.4) | 213 | 0.360987 | [0.359177, 0.362667] | 0.413146 | [0.347821, 0.479267] | 2000 |
| Model A | [0.4, 0.5) | 438 | 0.417566 | [0.416516, 0.418685] | 0.394977 | [0.350794, 0.438359] | 2000 |
| Model A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 353 | 0.378692 | [0.377496, 0.379744] | 0.419263 | [0.367119, 0.470247] | 2000 |
| Model B | [0.4, 0.5) | 318 | 0.418186 | [0.416435, 0.419978] | 0.380503 | [0.330246, 0.434212] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League SC3

661 matches. 254 half-time draws (38.43%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.238452 [0.232949, 0.243956] | 0.669925 [0.658839, 0.681011] |
| League | 0.500000 [0.500000, 0.500000] | 0.236609 [0.227708, 0.245511] | 0.666122 [0.647979, 0.684265] |
| Market | 0.532575 [0.487631, 0.574937] | 0.236953 [0.230334, 0.243667] | 0.666832 [0.653402, 0.680435] |
| Model A | 0.535273 [0.490864, 0.578433] | 0.236767 [0.230040, 0.243689] | 0.666453 [0.652783, 0.680472] |
| Model B | 0.503071 [0.459588, 0.547081] | 0.237239 [0.229446, 0.244933] | 0.667438 [0.651568, 0.683037] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.002699 | [-0.025101, 0.031438] | no difference shown | [-0.025508, 0.029931] | no difference shown | 2000 |
| Model B | AUC | Market | -0.029503 | [-0.088897, 0.029537] | no difference shown | [-0.088897, 0.025326] | no difference shown | 2000 |
| Model A | Brier | League | 0.000157 | [-0.002762, 0.002969] | no difference shown | [-0.001172, 0.002969] | no difference shown | 2000 |
| Model B | Brier | League | 0.000630 | [-0.001464, 0.002592] | no difference shown | [-0.000831, 0.002961] | no difference shown | 2000 |
| Model A | Log loss | League | 0.000331 | [-0.005773, 0.006167] | no difference shown | [-0.002451, 0.006167] | no difference shown | 2000 |
| Model B | Log loss | League | 0.001315 | [-0.003040, 0.005418] | no difference shown | [-0.001698, 0.006174] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 661 | 0.427239 | [0.427239, 0.427239] | 0.384266 | [0.346445, 0.422088] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 661 | 0.382320 | [0.382320, 0.382320] | 0.384266 | [0.346445, 0.422088] | 2000 |
| League | [0.4, 0.5) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.3, 0.4) | 168 | 0.386971 | [0.384866, 0.389042] | 0.351190 | [0.280195, 0.425303] | 2000 |
| Market | [0.4, 0.5) | 493 | 0.419803 | [0.418664, 0.421068] | 0.395538 | [0.351240, 0.439518] | 2000 |
| Market | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.3, 0.4) | 121 | 0.364782 | [0.362517, 0.366975] | 0.363636 | [0.279967, 0.453125] | 2000 |
| Model A | [0.4, 0.5) | 540 | 0.420354 | [0.419238, 0.421499] | 0.388889 | [0.347820, 0.431007] | 2000 |
| Model A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 329 | 0.380694 | [0.379817, 0.381506] | 0.386018 | [0.334319, 0.440899] | 2000 |
| Model B | [0.4, 0.5) | 332 | 0.416681 | [0.414970, 0.418378] | 0.382530 | [0.332326, 0.435827] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League SP1

1,433 matches. 635 half-time draws (44.31%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.247018 [0.243260, 0.250676] | 0.687178 [0.679610, 0.694547] |
| League | 0.500000 [0.500000, 0.500000] | 0.247248 [0.243177, 0.251213] | 0.687650 [0.679438, 0.695646] |
| Market | 0.573541 [0.545025, 0.602266] | 0.243531 [0.238620, 0.248166] | 0.680117 [0.669867, 0.689664] |
| Model A | 0.573592 [0.543996, 0.602536] | 0.243515 [0.238697, 0.248226] | 0.680097 [0.670013, 0.689852] |
| Model B | 0.533685 [0.503941, 0.564036] | 0.247362 [0.242116, 0.252176] | 0.687920 [0.677226, 0.697707] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | 0.000051 | [-0.009817, 0.009968] | no difference shown | [-0.009817, 0.009968] | no difference shown | 2000 |
| Model B | AUC | Market | -0.039857 | [-0.068562, -0.010652] | worse | [-0.068562, -0.010652] | worse | 2000 |
| Model A | Brier | Market | -0.000016 | [-0.000959, 0.000972] | no difference shown | [-0.000959, 0.000973] | no difference shown | 2000 |
| Model B | Brier | Market | 0.003830 | [0.001531, 0.006219] | worse | [0.001546, 0.006219] | worse | 2000 |
| Model A | Log loss | Market | -0.000019 | [-0.002035, 0.002071] | no difference shown | [-0.002035, 0.002082] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.007804 | [0.002967, 0.012722] | worse | [0.003025, 0.012722] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1433 | 0.427239 | [0.427239, 0.427239] | 0.443126 | [0.417306, 0.468266] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1433 | 0.421151 | [0.421151, 0.421151] | 0.443126 | [0.417306, 0.468266] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 30 | 0.262553 | [0.254205, 0.269382] | 0.300000 | [0.135090, 0.461538] | 2000 |
| Market | [0.3, 0.4) | 444 | 0.367573 | [0.365517, 0.369769] | 0.371622 | [0.326190, 0.418185] | 2000 |
| Market | [0.4, 0.5) | 918 | 0.446265 | [0.444399, 0.448087] | 0.476035 | [0.442997, 0.507659] | 2000 |
| Market | [0.5, 0.6) | 41 | 0.517727 | [0.514852, 0.520638] | 0.585366 | [0.428571, 0.736873] | 2000 |
| Market | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 49 | 0.262699 | [0.256657, 0.267832] | 0.306122 | [0.177745, 0.440017] | 2000 |
| Model A | [0.3, 0.4) | 305 | 0.354824 | [0.353173, 0.356535] | 0.344262 | [0.290779, 0.398031] | 2000 |
| Model A | [0.4, 0.5) | 1046 | 0.444976 | [0.443352, 0.446551] | 0.475143 | [0.444013, 0.503846] | 2000 |
| Model A | [0.5, 0.6) | 33 | 0.524942 | [0.519612, 0.530698] | 0.545455 | [0.363636, 0.710620] | 2000 |
| Model A | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 558 | 0.371346 | [0.370042, 0.372527] | 0.405018 | [0.363471, 0.444656] | 2000 |
| Model B | [0.4, 0.5) | 875 | 0.430751 | [0.429430, 0.432076] | 0.467429 | [0.434427, 0.500570] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League SP2

1,734 matches. 810 half-time draws (46.71%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.250511 [0.246986, 0.253953] | 0.694214 [0.687114, 0.701149] |
| League | 0.500000 [0.500000, 0.500000] | 0.248954 [0.247077, 0.250787] | 0.691054 [0.687292, 0.694728] |
| Market | 0.541876 [0.514999, 0.567729] | 0.247917 [0.245010, 0.250853] | 0.688971 [0.683074, 0.694921] |
| Model A | 0.537259 [0.510703, 0.564181] | 0.248118 [0.245474, 0.250748] | 0.689368 [0.684004, 0.694698] |
| Model B | 0.511811 [0.486714, 0.537774] | 0.249356 [0.246300, 0.252463] | 0.691872 [0.685685, 0.698156] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | -0.004617 | [-0.016158, 0.006652] | no difference shown | [-0.016158, 0.006652] | no difference shown | 2000 |
| Model B | AUC | Market | -0.030066 | [-0.062207, 0.000641] | no difference shown | [-0.062207, 0.000586] | no difference shown | 2000 |
| Model A | Brier | Market | 0.000201 | [-0.000666, 0.001053] | no difference shown | [-0.000587, 0.001115] | no difference shown | 2000 |
| Model B | Brier | Market | 0.001440 | [-0.000396, 0.003327] | no difference shown | [-0.000130, 0.003327] | no difference shown | 2000 |
| Model A | Log loss | Market | 0.000397 | [-0.001372, 0.002129] | no difference shown | [-0.001209, 0.002254] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.002901 | [-0.000824, 0.006724] | no difference shown | [-0.000287, 0.006724] | no difference shown | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1734 | 0.427239 | [0.427239, 0.427239] | 0.467128 | [0.442907, 0.490787] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1734 | 0.461252 | [0.461252, 0.461252] | 0.467128 | [0.442907, 0.490787] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.3, 0.4) | 164 | 0.379646 | [0.376646, 0.382571] | 0.378049 | [0.305174, 0.450876] | 2000 |
| Market | [0.4, 0.5) | 1469 | 0.453780 | [0.452351, 0.455267] | 0.471069 | [0.445736, 0.497601] | 2000 |
| Market | [0.5, 0.6) | 98 | 0.517034 | [0.515572, 0.518693] | 0.551020 | [0.447368, 0.647632] | 2000 |
| Market | [0.6, 0.7) | 3 | 0.600000 | [0.600000, 0.600000] | 0.666667 | [0.000000, 1.000000] | 1904 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.3, 0.4) | 81 | 0.361304 | [0.358455, 0.364028] | 0.370370 | [0.264368, 0.477285] | 2000 |
| Model A | [0.4, 0.5) | 1568 | 0.455715 | [0.454530, 0.456826] | 0.470663 | [0.445157, 0.496486] | 2000 |
| Model A | [0.5, 0.6) | 84 | 0.528488 | [0.524628, 0.532656] | 0.500000 | [0.397582, 0.613341] | 2000 |
| Model A | [0.6, 0.7) | 1 | 0.600000 | [0.600000, 0.600000] | 0.000000 | [0.000000, 0.000000] | 1243 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 121 | 0.381948 | [0.380797, 0.383141] | 0.371901 | [0.288284, 0.459690] | 2000 |
| Model B | [0.4, 0.5) | 1613 | 0.443067 | [0.442258, 0.443865] | 0.474272 | [0.449202, 0.499070] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>

## League T1

1,277 matches. 496 half-time draws (38.84%).

| Forecast | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Constant | 0.500000 [0.500000, 0.500000] | 0.239055 [0.235181, 0.242702] | 0.671140 [0.663335, 0.678485] |
| League | 0.500000 [0.500000, 0.500000] | 0.239248 [0.235502, 0.242774] | 0.671533 [0.663991, 0.678632] |
| Market | 0.578124 [0.546171, 0.609698] | 0.233322 [0.228052, 0.238664] | 0.658938 [0.648223, 0.669896] |
| Model A | 0.576235 [0.545072, 0.606363] | 0.233257 [0.227703, 0.239016] | 0.658731 [0.647241, 0.670559] |
| Model B | 0.546456 [0.513437, 0.577360] | 0.236822 [0.232118, 0.241335] | 0.666487 [0.656939, 0.675707] |

| Model | Metric | Best baseline | Difference | Fixed 95% interval | Fixed result | Reselected 95% interval | Reselected result | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | AUC | Market | -0.001890 | [-0.015453, 0.010899] | no difference shown | [-0.015453, 0.010899] | no difference shown | 2000 |
| Model B | AUC | Market | -0.031668 | [-0.065115, 0.002915] | no difference shown | [-0.065115, 0.002915] | no difference shown | 2000 |
| Model A | Brier | Market | -0.000065 | [-0.000922, 0.000838] | no difference shown | [-0.000922, 0.000838] | no difference shown | 2000 |
| Model B | Brier | Market | 0.003500 | [0.001569, 0.005457] | worse | [0.001569, 0.005457] | worse | 2000 |
| Model A | Log loss | Market | -0.000206 | [-0.002068, 0.001753] | no difference shown | [-0.002068, 0.001753] | no difference shown | 2000 |
| Model B | Log loss | Market | 0.007550 | [0.003424, 0.011665] | worse | [0.003424, 0.011665] | worse | 2000 |

<details>
<summary>Calibration by forecast and probability bin</summary>

| Forecast | Bin | Matches | Mean forecast | 95% interval | Draw rate | 95% interval | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.4, 0.5) | 1277 | 0.427239 | [0.427239, 0.427239] | 0.388410 | [0.361785, 0.413469] | 2000 |
| Constant | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Constant | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.3, 0.4) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.4, 0.5) | 1277 | 0.429648 | [0.429648, 0.429648] | 0.388410 | [0.361785, 0.413469] | 2000 |
| League | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| League | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.2, 0.3) | 33 | 0.264222 | [0.256871, 0.269810] | 0.181818 | [0.062500, 0.321457] | 2000 |
| Market | [0.3, 0.4) | 458 | 0.369389 | [0.367246, 0.371525] | 0.331878 | [0.290386, 0.373920] | 2000 |
| Market | [0.4, 0.5) | 783 | 0.423419 | [0.422379, 0.424541] | 0.429119 | [0.394206, 0.463131] | 2000 |
| Market | [0.5, 0.6) | 1 | 0.513678 | [0.513678, 0.513678] | 1.000000 | [1.000000, 1.000000] | 1255 |
| Market | [0.6, 0.7) | 2 | 0.600000 | [0.600000, 0.600000] | 0.500000 | [0.000000, 1.000000] | 1709 |
| Market | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Market | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.1, 0.2) | 1 | 0.115385 | [0.115385, 0.115385] | 0.000000 | [0.000000, 0.000000] | 1298 |
| Model A | [0.2, 0.3) | 49 | 0.262828 | [0.256732, 0.268039] | 0.224490 | [0.111111, 0.345472] | 2000 |
| Model A | [0.3, 0.4) | 394 | 0.355204 | [0.353844, 0.356594] | 0.314721 | [0.269121, 0.359897] | 2000 |
| Model A | [0.4, 0.5) | 831 | 0.423615 | [0.422536, 0.424774] | 0.433213 | [0.398997, 0.465281] | 2000 |
| Model A | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.6, 0.7) | 2 | 0.600000 | [0.600000, 0.600000] | 0.500000 | [0.000000, 1.000000] | 1709 |
| Model A | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model A | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.0, 0.1) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.1, 0.2) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.2, 0.3) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.3, 0.4) | 338 | 0.377117 | [0.375833, 0.378382] | 0.340237 | [0.288404, 0.393942] | 2000 |
| Model B | [0.4, 0.5) | 939 | 0.430382 | [0.429271, 0.431524] | 0.405751 | [0.375517, 0.436208] | 2000 |
| Model B | [0.5, 0.6) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.6, 0.7) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.7, 0.8) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.8, 0.9) | 0 | unavailable | unavailable | unavailable | unavailable | 0 |
| Model B | [0.9, 1.0] | 0 | unavailable | unavailable | unavailable | unavailable | 0 |

</details>
