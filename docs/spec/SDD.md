# Software Design Description

How the software is built to meet each requirement, item by item, with the code and tests that carry it.

## Document control

| Field               | Value                                                                                                                                |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| Product             | Name of the software.                                                                                                                |
| Target version      | The release this document describes.                                                                                                 |
| Scope               | The design of what [SRS.md](SRS.md) requires, and nothing it does not.                                                               |
| Authority           | This document decides how the software is built. Where code and this document disagree, one is wrong; say which, with evidence.      |
| Companion documents | [SRS.md](SRS.md) states what the software must do.                                                                                   |
| Change control      | Only the owner's word changes a sentence. A change edits the exact lines. Git records the change. No decision record is written.     |

## Normative language

This document states no requirement. `MUST` and `MUST NOT` do not occur in it.

## Conventions

- The chapters and the sections follow the parts of the software: its interfaces, its data, its sequences and its operation. They do not copy the sections of the SRS.
- Each item is a `#### SDD-<chapter>.<section>.<n> Title` heading. One item states one technical contract.
- A trace comment follows it: `<!-- id: SDD-x.y.z | implements: SRS-XX-nn | code: path#Symbol | tests: path -->`. Each requirement that it implements also names the item.
- An item names its code and its tests. An item with no code or no test yet cites the task in `docs/tasks/` (or the issue) that carries the work: `gap: #N` in its trace comment.
- The text of an item is lists and tables. One sentence is on one line, and a line has 60 words or less.
- An item states no behavior that no SRS item requires. A new behavior goes to the SRS first.
- The document holds no status and no history.
- Items are numbered in reading order. A cited item is never renumbered; new items are appended.

Example, not part of the specification:

```text
#### SDD-1.1.1 Reject a request without a credential
<!-- id: SDD-1.1.1 | implements: SRS-XX-01 | code: src/http/auth.ts#requireCredential | tests: tests/http/auth.test.ts | gap: #12 -->

- The request handler calls `requireCredential` before routing.
- With no credential, `requireCredential` returns the rejection response.
- It logs the request id one time.

| Case | Status | Body |
| --- | --- | --- |
| No credential | 401 | The name of the missing credential |
```

## 1. Prediction

#### SDD-1.1 Models and match history
<!-- id: SDD-1.1 | implements: SRS-PR-02, SRS-PR-03, SRS-PR-04 | code: src/predict_v4.py, src/history.py | tests: tests/test_predict.py, tests/test_feature_time.py -->

- `V4Predictor.load` reads the paths file of the models, the saved models, the two median files and the match history.
- `dataset_path` gives the history: the file of the local update, else the dataset with expected goals, else the supplied history.
- `MatchHistory.form` takes the five last matches of a team before a date and gives the mean of each statistic.
- `V4Predictor.predict` fills a feature that the row does not have from the median file of its model.

#### SDD-1.2 Team names
<!-- id: SDD-1.2 | implements: SRS-PR-05 | code: src/utils.py | tests: tests/test_predict.py -->

- `resolve_team_name` tries an equal name, an equal name with no regard to capitals, a name with no club suffix, an acronym, and then the nearest name above a limit.
- It gives no name when no stored name is near enough.

#### SDD-1.3 The two estimates and their difference
<!-- id: SDD-1.3 | implements: SRS-PR-06, SRS-PR-07 | code: src/predict_v4.py, src/v4_steps.py | tests: tests/test_reported_metrics.py -->

- `normalized_draw_prob` divides the reciprocal of the draw odds by the sum of the three reciprocals.
- `V4Predictor.predict` calibrates the estimate of each model, subtracts the estimate of model B from the estimate of model A, and rounds only the values of the result.
- `edge` is the same subtraction for the training script.

## 2. Scan and picks

#### SDD-2.1 Fixture sources
<!-- id: SDD-2.1 | implements: SRS-SC-01, SRS-SC-02, SRS-SC-03, SRS-SC-04, SRS-SC-05 | code: src/scan_v4.py | tests: tests/test_scan.py -->

- `fetch_fdco_fixtures` downloads the fixture feed, and `load_fixtures_from_csv` reads a file of the user. The two use `_read_fixtures`.
- `_read_fixtures` reads the text as UTF-8 and then as Latin-1, leaves out a row with a bad date or a past date, and compares the kickoff of a fixture of today with the time of the zone `Europe/London`.
- `_odds` gives the three odds of the first bookmaker whose three values are finite.
- `main` adds `DEMO_FIXTURES` only with the option `--demo`, and it prints a download error to the error output.

#### SDD-2.2 Filter and half-time odds
<!-- id: SDD-2.2 | implements: SRS-SC-06, SRS-SC-07 | code: src/scan_v4.py | tests: tests/test_scan.py -->

- `main` keeps a result whose difference is the value of `--min-edge` or more; the default is 0. The option `--show-pass` keeps each result.
- `_enrich_with_ht_odds` asks the odds service only when the variable `ODDS_API_KEY` is set. It adds the half-time odds to each fixture that it can match, and a failure of the service leaves the results as they are.

#### SDD-2.3 Picks report
<!-- id: SDD-2.3 | implements: SRS-SC-08 | code: src/picks.py | tests: tests/test_scan.py -->

- `build_picks_report` scans the feed, keeps the results above its minimum difference (default 0.01) and adds a context to each one.
- The context holds the statistics of the league, the five last results of each team and the previous meetings of the two teams.
- The report has no value that JSON cannot hold.

## 3. Training steps

#### SDD-3.1 Partitions, medians and scale
<!-- id: SDD-3.1 | implements: SRS-TR-01, SRS-TR-02 | code: src/v4_steps.py, src/train_v4.py | tests: tests/test_split_and_fit.py -->

- `split_rows` cuts the rows at 70 percent and at 85 percent of their number, in the order of the table.
- `training_medians` gives the median of each feature of the two models from the training rows; a feature with no value gets 0.
- `scale_market` fits the scale of the market features on the training rows and applies it to the three parts.
- `src/train_v4.py` calls the two functions with the training rows only; a test reads the arguments of the calls from the text of the script.

#### SDD-3.2 Fits, tuning and selection
<!-- id: SDD-3.2 | implements: SRS-TR-03, SRS-TR-04, SRS-TR-05 | code: src/v4_steps.py, src/train_v4.py | tests: tests/test_split_and_fit.py -->

- `fit_market` fits the logistic regression of model A; `fit_xgboost` and `fit_lightgbm` fit the two candidates of model B. Each fit gets the training rows and their results.
- `tune_elo` and `tune_decay` fit on the first part of the training rows and score on the rest of the training rows.
- The two candidates of model B stop early on the validation rows, and `select_model_b` takes the candidate with the higher validation score.

#### SDD-3.3 Calibration and reported scores
<!-- id: SDD-3.3 | implements: SRS-TR-06, SRS-TR-07 | code: src/v4_steps.py, src/train_v4.py | tests: tests/test_split_and_fit.py, tests/test_reported_metrics.py -->

- `calibrate` fits an isotonic regression on the validation estimates and limits each calibrated estimate to the range from 0.01 to 0.99.
- `scores` gives the area under the curve and the Brier score; `market_scores` scores the market estimate on the rows with valid odds; `constant_forecast` is the rate of the training results.
- `src/train_v4.py` calls `scores` with the test results and the calibrated test estimates.

#### SDD-3.4 The team goal model
<!-- id: SDD-3.4 | implements: SRS-TR-08 | code: src/dixon_coles.py | tests: tests/test_dixon_coles.py -->

- `DixonColes.fit` minimizes the weighted loss of the half-time scores with the gradient from `_loss_and_gradient`.
- The attack values of the teams add to zero after the fit.

## 4. Data update

#### SDD-4.1 Season files
<!-- id: SDD-4.1 | implements: SRS-UP-01, SRS-UP-02 | code: src/update_data.py | tests: tests/test_update.py -->

- `download_current_season` asks for each season file from the last recorded season of a league to the present season, with the date of the stored file in the request.
- It reads the answer with `_read_results` before it writes the file, so an answer that is no result table changes no file. An answer `304` counts as a file with no change.
- It raises an error when no league gives a file or an answer `304`.
- `find_new_matches` gives the matches of the season files that the history does not hold, one row for each match key, with complete scores only.

#### SDD-4.2 Local history and refit
<!-- id: SDD-4.2 | implements: SRS-UP-03, SRS-UP-04 | code: src/update_data.py | tests: tests/test_update.py -->

- `main` writes the updated history and the fitted team models to the folder of the local update. It does not write the supplied history.
- The option `--full` builds the local history again from the supplied history and the season files.
- The option `--skip-refit` leaves the team models as they are; the next update with no such option runs `refit_submodels` one time.

#### SDD-4.3 Rows of the builder and of the update
<!-- id: SDD-4.3 | implements: SRS-UP-05, SRS-UP-06, SRS-UP-07 | code: src/build_mega_dataset.py, src/update_data.py | tests: tests/test_raw_matches.py, tests/test_predict.py -->

- `load_and_process_all_data` of the builder reads each raw season file, leaves out a row with no date, no team or no half-time score, and skips a file with no required column.
- `incremental_update` gives each new match the same result, target and odds values as the builder gives.
- `compute_features_for_new_rows` computes the form of a new match from the earlier matches of each team at home and away.

#### SDD-4.4 Market features
<!-- id: SDD-4.4 | implements: SRS-UP-08 | code: src/features.py, src/v4_steps.py | tests: tests/test_raw_matches.py -->

- `transform_odds` and `engineer_market_features` give the logarithm of each recorded price and the spread of the draw prices of the bookmakers.
- They change no recorded price, and the spread ignores a bookmaker with no price.

## 5. Data truth

#### SDD-5.1 The target and the score proxies
<!-- id: SDD-5.1 | implements: SRS-DA-02, SRS-DA-03, SRS-DA-04 | code: src/features.py, src/update_data.py, src/referee_model.py, src/v4_steps.py, src/elo.py, src/dixon_coles.py | tests: tests/test_target.py -->

- `create_target` gives the target from the two half-time goals; the update, the referee reader and the referee model give the same target for the same scores.
- `_read_results` of the update and `RefereeModel.fit` leave out a row with no half-time goal.
- `clean_training_rows` leaves out each row that is marked as a row with a full-time score only.
- For a league with full-time scores only, the rating system updates the ratings and stores no training estimate, and the team goal model scales the goals with its half-time factor.

#### SDD-5.2 Features in time
<!-- id: SDD-5.2 | implements: SRS-DA-05, SRS-DA-06, SRS-DA-07 | code: src/features.py, src/build_mega_dataset.py, src/history.py, src/merge_understat_xg.py, src/elo.py | tests: tests/test_feature_time.py -->

- `compute_rolling_form`, `add_rest_days` and `compute_rolling_stats` take for each match only the earlier rows of each team.
- `compute_rolling_xg_features` and `reconstruct_history` use the expected goals of earlier dates only.
- `MatchHistory.league_features` and `compute_league_draw_rates` give the rate of a league from the results that are more than 30 days before the match, and no rate before 50 results.
- `EloRatingSystem` gives each match the ratings from before it and then updates them.

#### SDD-5.3 Stored histories and the replay of the saved models
<!-- id: SDD-5.3 | implements: SRS-DA-08, SRS-DA-09 | code: src/history.py, src/predict_v4.py, src/v4_steps.py, models/v4/v4_metrics.json | tests: tests/test_data_files.py -->

- One test class for each stored history file applies the same rules to the file; a rule that a file breaks is marked for that file only.
- The replay builds the three partitions again from the supplied history with `split_rows`, makes the inputs with `build_X` and the saved medians and scale, and scores the saved models with `scores`.
- It compares the numbers of rows, the periods, the feature lists and each score with the saved metrics file.

## 6. Evaluation

#### SDD-6.1 Inputs and baselines
<!-- id: SDD-6.1 | implements: SRS-EV-02, SRS-EV-03 | code: src/evaluate.py | tests: tests/test_evaluate.py -->

- `prepare` checks the three match tables, raises an error for a table that is not valid or for a match in two partitions, and records each date that two partitions share.
- The constant baseline is the rate of the training results, and the league baseline is the rate of the training results of the league.
- `market_probability` gives the market share from the full-time odds; `fit_market` fits its calibration on the validation rows, and `forecasts` limits the market baseline to the range from 0.01 to 0.99.

#### SDD-6.2 Metrics and groups
<!-- id: SDD-6.2 | implements: SRS-EV-04, SRS-EV-05 | code: src/evaluate.py | tests: tests/test_evaluate.py -->

- `auc`, `brier`, `log_loss` and `calibration` give the four measures; equal estimates count as half a pair, and a calibration bin with no match has no value.
- `seasons` keeps a season label of the input and makes a label from the date where the input has none.
- `groups` gives the same matches to each forecast of a group.

#### SDD-6.3 Intervals, comparisons and the report
<!-- id: SDD-6.3 | implements: SRS-EV-06, SRS-EV-07, SRS-EV-08 | code: src/evaluate.py | tests: tests/test_evaluate.py -->

- `bootstrap` draws the test matches again in pairs, so each forecast gets the same matches in each draw; a fixed seed gives the same draws.
- `interval` gives the value, the percentile limits and the number of draws with a defined value.
- `best_baselines`, `differences` and `verdict` compare a model with the best baseline of a metric, in the direction of that metric.
- `report` writes each group with its metrics, its calibration table, its comparisons and the command of the run.

## 7. Candidate experiments

#### SDD-7.1 Clean inputs and periods
<!-- id: SDD-7.1 | implements: SRS-EX-02, SRS-EX-03 | code: src/clean_matches.py | tests: tests/test_clean_matches.py -->

- `clean_matches` gives the accepted matches and the rejected source rows; each source row is in one of the two results, and a rejected row has one reason.
- `strict_periods` cuts the matches at two dates, so that no date is in two periods. It does not change its input.

#### SDD-7.2 Candidate features and estimators
<!-- id: SDD-7.2 | implements: SRS-EX-04, SRS-EX-05, SRS-EX-06, SRS-EX-07 | code: src/candidates.py | tests: tests/test_candidates.py -->

- `features` makes the inputs of each candidate for the full ordered set of matches and fits nothing. It reads the earlier fixtures of each team and of each league only, and a league with no earlier result gets fixed neutral values.
- `fit_candidate` fits the spline knots, the category sets and the scales on the training rows that it receives, and it refuses a training row with no complete half-time score.
- `CandidateModel.predict_proba` is the one path of each estimate; the candidate D adds the chance of a draw with goals to the chance of a half with no goal.

#### SDD-7.3 Selection, saved models and replay
<!-- id: SDD-7.3 | implements: SRS-EX-08, SRS-EX-09, SRS-EX-10 | code: src/experiments.py, src/experiment_report.py | tests: tests/test_experiments.py -->

- `choose` takes the setting of each candidate and the primary candidate by the Brier score of the validation matches.
- `save_model` refuses to write over a saved model, and `load_model` refuses a file whose digest is not the digest of the selection; `select` and `replay` refuse a second run.
- `attach_candidates` puts each candidate estimate beside the reference forecast by the match identifier and raises an error when the fixtures differ.
- `src/experiment_report.py` builds its reports from the frozen replay only.

## 8. Price replay

#### SDD-8.1 Verified quotes
<!-- id: SDD-8.1 | implements: SRS-BT-02 | code: src/quote_matches.py | tests: tests/test_quote_matches.py, tests/test_data_files.py -->

- `match_quotes` reads the fixture identities, the half-time quotes and the full-time quotes. It uses no forecast and no result, makes no network request and writes no file.
- It compares each quote time in UTC and gives each source row to the accepted result or to the rejected result with one reason.
- `load_quotes` reads the local quote files and calls `match_quotes`.

#### SDD-8.2 Stakes and settlement
<!-- id: SDD-8.2 | implements: SRS-BT-03, SRS-BT-04 | code: src/backtest.py | tests: tests/test_backtest.py -->

- `stakes` gives one unit where the estimate multiplied by the price is greater than 1, and it raises an error for a value that is no probability or no price.
- `settle` pays the price minus 1 for a level half-time score and takes the unit for a different score. It leaves out a match with no complete half-time score and needs one identifier for each event.
- A second result column pays 98 percent of each win, with the same stakes.

#### SDD-8.3 Returns and paired comparison
<!-- id: SDD-8.3 | implements: SRS-BT-05, SRS-BT-06 | code: src/backtest.py | tests: tests/test_backtest.py -->

- `daily` adds the stakes and the results of one kickoff date in UTC; `totals` gives the stake, the net result, the return and the drawdown from the dates in their order.
- `paired` draws whole dates again, with the same dates for each forecast, and gives each difference from the market forecast with an interval.
- It raises an error when a forecast has different dates or events from the market forecast.
