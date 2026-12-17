# Stage 1 — Reference probabilities

The saved models reproduce the reported test AUC and Brier scores on a reconstruction. The original V3 file is absent.
The tests disprove strict time separation and identical inputs for the default predictor. These results measure probabilities only.

The replay uses `data/processed/mega_dataset_v2.parquet` and `data/xg/understat_all_xg.csv`.
It intercepts the output of `src/merge_understat_xg.py` in memory. It uses the reported test end date as the cutoff.
It uses the saved V4 models, medians, scaler and calibrators. It does not refit the models.
The original match list, order and file digest remain unverified. The metrics and manifest contain no reference list or digest for comparison.

## How to read the evidence

“Proven” applies to the stated inputs and assertions. “False” means a test found a counterexample and retains the assertion under `unittest.expectedFailure`.
“Not proven” means the required evidence is absent. A skip does not count as proof.
A difference in stored features alone does not identify its cause.

The commands after the table supply the evidence. **T** gives test names, results, assertion details and data counts.
**S** gives the source text and input paths. **R** gives the available raw seasons.
The file tests use these names under `data/processed/`.

- Legacy uses `dataset.parquet`.
- Audit uses `mega_dataset.parquet`. This name identifies the file under test. Its identity with the earlier audit snapshot remains unverified.
- Bundled uses `mega_dataset_v2.parquet`.
- Local uses `current/matches.parquet`.
- ReportedV3 uses `mega_dataset_v3.parquet`.

The test class for each history is `TestStored` plus its name. Each file has separate results. The file checks run in `tests/test_data_files.py`.
The prediction comparison uses Chelsea versus Man City in E0 on 2024-08-18 (T). It compares the ordered matrices at the estimator inputs.

| Step | Rule | Test name | Status | Evidence |
|---|---|---|---|---|
| Raw CSV | Preserve valid scores, dates, teams, league and prices. Reject incomplete required fields. | `test_builder_preserves_valid_raw_matches` | proven | T. The loader preserved the valid fixture rows and excluded the malformed rows and file. |
| Update | Keep each completed match once and preserve builder values. | `test_incremental_rows_match_builder_rows` | proven | T. The local fixture included a known row, new rows, a duplicate and an incomplete score. |
| Prices | Calculate logs and draw spread from the available prices. | `test_market_features_match_raw_odds` | proven | T. Independent logarithms and price ranges agree, including a missing quote. |
| Target | Only equal half-time scores give a draw. | `test_target_depends_only_on_half_time_goals` | proven | T. Reversal of each full-time draw outcome left the labels unchanged. |
| Target | All four calculations agree for complete scores. | `test_all_four_target_paths_agree` | proven | T. Builder, incremental update, referee CSV and referee fit match the same hand labels. |
| Target | The feature code leaves incomplete scores unlabeled. | `test_incomplete_half_time_scores_have_no_target` | false | T. Missing home, away and both scores each received 0. |
| Target | The referee CSV reader leaves incomplete scores unlabeled. | `test_referee_csv_incomplete_scores_have_no_target` | false | T. Each incomplete pair received 0. |
| Target | The update parser rejects incomplete scores. | `test_incremental_parser_excludes_incomplete_scores` | proven | T. Only the complete score pairs remained. |
| Target | The referee fit excludes incomplete scores. | `test_referee_fit_excludes_incomplete_scores` | proven | T. The global rate and profile counts agree with the complete rows alone. |
| Eligibility | V4 excludes marked full-time proxies before the split. | `test_supervised_rows_exclude_full_time_proxies` | proven | T. The filter excluded marked MLS and Liga MX rows even with supplied labels. The reconstruction retained no rows from those leagues. |
| Eligibility | The filter requires actual half-time scores even without a proxy flag. | `test_supervised_rows_require_complete_half_time_scores` | false | T. The filter retained 3 incomplete pairs with labels and a false flag. |
| Elo proxies | Full-time results may change ratings only. | `test_elo_proxy_updates_ratings_only` | proven | T. Both proxy leagues changed ratings. Only actual half-time outcomes reached the logistic fit. |
| Dixon-Coles proxies | Only designated leagues use full-time substitutes. Preserve actual scores and apply the league scale. | `test_dixon_coles_proxy_scope_and_scale` | proven | T, S. The optimizer received the proxy scores only for MLS and Liga MX. The league scale was 0.45. The global rate used actual half-time scores. |
| Form | Goals, goal differences and rest use prior dates at both venues. | `test_form_and_rest_ignore_current_and_future_results` | proven | T. Independent histories agree. The mutation changed later form only. |
| Statistics | Restrict shots, accuracy, corners, fouls and cards to prior dates. | `test_rolling_stats_ignore_current_and_future_values` | proven | T. The protected rows stayed fixed. Later statistics changed. |
| Expected goals | With distinct dates, exclude current and future results. | `test_xg_features_ignore_current_and_future_values` | proven | T. All calculated expected-goals features stayed fixed through the changed row. |
| Expected goals | Exclude other matches on the same date. | `test_same_day_xg_features_exclude_other_results` | false | T. The same-day away expected-goals mean changed from 0.6875 to 5.45. |
| Understat | The merge excludes current and future results on distinct dates. | `test_understat_merge_excludes_current_and_later_results` | proven | T. The in-memory merge changed later features only. |
| Understat | The merge excludes other matches on the same date. | `test_understat_merge_excludes_same_day_results` | false | T. A change to the other fixture changed the away mean from 0.7 to 5.45. |
| Team history | The update and predictor use the correct team and only prior dates. | `test_match_history_uses_only_prior_team_results` | proven | T. Both team histories agree across venues before and after the mutation. |
| League | Both paths require sufficient outcomes strictly before the cutoff. | `test_league_rate_uses_only_eligible_history` | proven | T, S. Both paths match a direct filter with a 30-day exclusion and a minimum of 50 labels. |
| Elo ratings | Earlier and current rating inputs exclude later scores on distinct dates. | `test_elo_ratings_use_only_previous_matches` | proven | T. Only later rating inputs changed. |
| Elo ratings | Same-day results cannot affect ratings for another fixture. | `test_same_day_elo_ratings_exclude_other_results` | false | T. The same-day rating difference changed sign. |
| Elo probabilities | Full fit and replay exclude later scores from earlier probabilities. | `test_elo_training_probabilities_exclude_future_results` | false | T. A late score changed even the first probability through the fitted probability model. |
| Dixon-Coles | Early rates exclude current and future scores. | `test_dixon_coles_early_rates_exclude_future_results` | false | T. An early result changed the common rate for earlier rows from 0.35 to about 0.3333. |
| Dixon-Coles | Decay selection excludes later results from earlier holdout forecasts. | `test_dixon_coles_holdout_excludes_future_results` | false | T. A late result changed earlier probabilities after decay selection. |
| Dixon-Coles | With fixed decay, a later holdout result leaves earlier features unchanged. | `test_dixon_coles_fixed_decay_holdout_ignores_future_results` | proven | T. The final fit changed. All features from the early fit stayed fixed. |
| Referee | A result cannot affect its own or earlier adjustments. | `test_referee_adjustments_exclude_future_results` | false | T. A later result changed earlier adjustments for an active referee profile. |
| Split | All validation dates follow all train dates. | `test_validation_starts_after_training_ends` | false | T. The positional split put 2024-01-07 on both sides. |
| Split | All test dates follow all validation dates. | `test_test_period_starts_after_validation_ends` | false | T. Both sides contain 2024-01-09. |
| Reported split | Train and validation dates are disjoint. | `test_reported_train_validation_dates_are_disjoint` | false | T. On 2018-08-19 the replay assigns 19 rows to train and 16 to validation. |
| Reported split | Validation and test dates are disjoint. | `test_reported_validation_test_dates_are_disjoint` | false | T. On 2022-04-30 the replay assigns 46 rows to validation and 73 to test. |
| Selection | Test data cannot change the selected columns. | `test_feature_selection_excludes_test_rows` | false | T, S. Test values alone added `home_gf_r5` to Model B. Model A used train coverage. |
| Selection | Model B excludes all market and outcome columns. | `test_model_b_excludes_market_and_outcome_columns` | false | T. With sufficient coverage the selector accepts `api_draw_mean`, `api_draw_sharp` and `n_bookmakers`. |
| Saved columns | Reconstructed selection matches both saved lists and excludes those fields from B. | `test_reference_feature_lists_match_current_selection` | proven | T. The ordered lists agree for all 7 and 50 inputs. |
| Saved columns | Removal of test rows leaves the reconstructed Model B list unchanged. | `test_reference_feature_selection_is_unchanged_without_test_rows` | proven | T. The train-plus-validation list matches the full list. This result applies only to this reconstruction. |
| Saved columns | Train rows alone give the same Model B list. | `test_reference_feature_selection_uses_training_only` | false | T. Train-only selection omitted 28 statistics present in the full list. |
| Medians | Both models calculate replacements from train rows only. | `test_medians_use_training_rows_only` | proven | T. Extreme held-out values left the expected medians and absent-column fallback fixed. |
| Scaler | Only the training matrix sets the scale. | `test_scaler_uses_training_rows_only` | proven | T. Extreme validation and test inputs left the mean and scale fixed. |
| Fit | Only train rows enter the estimator fit matrices. | `test_estimator_fits_exclude_held_out_rows` | proven | T, S. The test captures the logistic, XGBoost and LightGBM fit inputs. The XGBoost test matrix carries labels for prediction only. |
| Team settings | Elo and Dixon-Coles use inner train partitions. | `test_team_model_tuning_stays_inside_training` | proven | T. The test traces the fit rows for each candidate and the separate decay evaluation rows. |
| Model B settings | Only validation data guide trials, early stopping and model choice after feature selection. | `test_model_b_selection_excludes_test_rows` | proven | T, S. A fixed trial exercises the objective. The test checks evaluation matrices and varies the test predictions. |
| Calibration | Both isotonic fits use validation predictions and labels only. | `test_calibrators_use_validation_only` | proven | T, S. Changes to test inputs left the fitted thresholds unchanged. |
| Validation reuse | Model B selection and calibration use disjoint matches. | `test_selection_and_calibration_rows_are_disjoint` | false | T, S. Both operations used all validation identifiers in the fixture. This overlap occurs within validation. |
| Normalization | Normalized home, draw and away probabilities sum to unity. | `test_market_probabilities_sum_to_one` | proven | T. The sum agrees after rotation of each price into the draw position. |
| Market | The direct baseline uses normalized full-time draw odds without half-time calibration. | `test_reported_market_uses_normalized_full_time_odds` | proven | T, S. The calculation uses Bet365 reciprocals and ignores the separate half-time price. README identifies the market. |
| Constant | Brier uses the scored labels. | `test_constant_brier_uses_scored_sample_labels` | proven | T. The direct squared error agrees. The shortcut p(1−p) applies when the constant equals the scored sample rate. |
| AUC | Give tied pairs half credit. | `test_auc_matches_hand_count_with_ties` | proven | T, S. The hand count gives (2 + 0.5) / 4. |
| Brier | Average the squared errors. | `test_brier_matches_hand_calculation` | proven | T, S. The expected value is (0.01 + 0.36 + 0.49 + 0.09) / 4. |
| Metrics | Align calibrated predictions with test labels and apply the same market mask to both arrays. | `test_scores_use_aligned_test_labels_and_probabilities` | proven | T, S. A missing middle price and known calibration values exercise both paths. |
| Edge | Each model uses its own calibrator. Subtract B from A before display rounding. | `test_inverted_edge_uses_unrounded_calibrated_probabilities` | proven | T, S. The test distinguishes subtraction before rounding from subtraction of the displayed probabilities. |
| Source | Available complete raw scores agree with Legacy. | `test_stored_matches_agree_with_available_raw_files` | proven | T. 6,922 rows matched on date and teams. Legacy lacks league and original prices. |
| Source | Scores and available raw prices agree with Audit, Bundled and Local. | `test_stored_matches_agree_with_available_raw_files` | false | T. Matched rows respectively total 14,996, 15,228 and 20,677. Each file has a B365H difference. Bundled and Local also differ on other prices, including missing values. |
| Coverage | Verify historical results and prices beyond the matched subset. | `test_stored_matches_agree_with_available_raw_files` | not proven | T, R. Unmatched rows total 3,575 Legacy, 178,641 Audit and 189,000 each for Bundled and Local. The raw comparison excludes API aggregates. |
| Keys | Each Legacy date and team pair occurs once. | `test_match_keys_are_unique` | false | T. 358 rows share keys, with 179 extra rows. |
| Keys | League, date and teams form a unique key in Audit, Bundled and Local. | `test_match_keys_are_unique` | proven | T. No repeated key within a league. |
| Duplicates | A match cannot repeat under another league code. | `test_matches_do_not_repeat_across_leagues` | false | T. Each larger history has 461 repeated pairs with identical dates, teams, scores and Bet365 prices. The replay places all repeats in train. |
| Duplicates | Legacy matches have unique league assignments. | `test_matches_do_not_repeat_across_leagues` | not proven | T. Legacy has no league column. |
| Dates | No stored date exceeds the newest completed raw result. | `test_match_dates_do_not_exceed_raw_results` | proven | T. The raw maximum is 2026-12-09. All available histories meet the global limit and all comparable leagues meet their own limits. |
| Dates | Each league has a verifiable raw date limit. | `test_match_dates_do_not_exceed_raw_results` | not proven | T, R. MLS and Liga MX lack result CSVs. Legacy lacks league codes. |
| Prices | Each observed Audit decimal price is finite and above 1. | `test_recorded_odds_are_valid` | proven | T. All 193,637 Audit rows have valid Bet365 triplets. |
| Prices | Each observed Bundled and Local price is finite and above 1. | `test_recorded_odds_are_valid` | false | T. Each file has 1 invalid API home mean and 2 invalid API away means. Missing prices have separate counts. |
| Prices | Original Legacy prices satisfy the price rule. | `test_recorded_odds_are_valid` | not proven | T. Only transformed prices remain. |
| Market | All eligible stored triplets normalize to unity. | `test_stored_market_probabilities_sum_to_one` | proven | T. The production draw component agrees with independent reciprocals. Eligible counts are 10,497 Legacy (from logs), 193,637 Audit, 204,227 Bundled and 209,663 Local. |
| Stored target | Each Legacy label has actual half-time scores. | `test_stored_targets_match_half_time_scores` | false | T. One label lacks a complete pair. |
| Stored target | Actual half-time scores determine every observed label in Audit, Bundled and Local. | `test_stored_targets_match_half_time_scores` | proven | T. Respectively 193,637, 193,870 and 199,319 labels agree. Neither Bundled nor Local labels its 10,358 proxy rows. |
| Stored features | Legacy and Audit reproduce independent prior-history calculations. | `test_stored_features_match_prior_history` | proven | T. All 10,497 Legacy rows agree on 8 form and rest fields. All 193,637 Audit rows agree on 37 fields including statistics and league rates. |
| Stored features | Bundled and Local reproduce the same calculations on non-proxy rows. | `test_stored_features_match_prior_history` | false | T. Across 37 fields, each file differs on 229 home goals-for means and 233 league rates, among other differences. |
| Audit scope | The audit sample establishes absence of future information for all features. | `test_elo_training_probabilities_exclude_future_results` | not proven | S. The audit mentions 10 rows and a total of 193,176. Its snapshot identity is unknown. The current fit has counterexamples. |
| Model A parity | Prediction matches the scaled reference inputs. | `test_model_a_prediction_matches_training_features` | false | T. The predictor substitutes medians for all three Pinnacle logs and the draw spread. These 4 of 7 inputs differ. |
| Model B parity | With identical reconstructed history and saved team models, prediction matches the reference. | `test_model_b_prediction_matches_training_features` | proven | T. All 50 ordered inputs agree for the selected match. |
| Model B parity | Bundled V2 and the saved team models reproduce the inputs. | `test_model_b_bundled_history_matches_training_features` | false | T. All 8 expected-goals inputs differ. |
| Model B parity | The current default predictor reproduces the inputs. | `test_model_b_default_history_matches_training_features` | false | T. The same 8 inputs differ, plus the Elo and Dixon-Coles probabilities. |
| File identity | The named input exists and agrees with the manifest and runtime choice. | `test_reported_dataset_is_available_and_identifiable` | false | T, S. The metrics name V3. The header and manifest name V2. The selector currently chooses Local. |
| V3 history | The original file meets the source, key, date, price, label and feature rules. | `TestStoredReportedV3` | not proven | T. All 8 file checks skip because the named V3 parquet is absent. |
| Reconstruction | Recover the recorded sizes, periods, draw rate and model inputs. | `test_reported_partitions_can_be_reconstructed` | proven | T. The merge gives 204,228 rows with 20,820 home expected-goals values. Of 193,826 eligible rows, 135,678 enter train, 29,074 validation and 29,074 test. |
| Identity | The original and reconstructed rows have identical values and order. | `test_reported_partitions_can_be_reconstructed` | not proven | T, S. The reported summaries agree. The original file and independent ordered match identifiers or digest are absent. |
| Market replay | Reproduce direct test AUC and Brier. | `test_reported_auc_and_brier_can_be_reproduced` | proven | T. AUC 0.5563738604 and Brier 0.2610999370 on all 29,074 test matches from 2022-04-30 through 2026-02-22. |
| Model A replay | Reproduce calibrated test AUC and Brier. | `test_reported_auc_and_brier_can_be_reproduced` | proven | T. AUC 0.5582318355 and Brier 0.2387131177 on the same labels. |
| Model B replay | Reproduce calibrated test AUC and Brier. | `test_reported_auc_and_brier_can_be_reproduced` | proven | T. AUC 0.5338792721 and Brier 0.2405483425 on the same labels. Mean A minus B is −0.0031909531. |
| Constant | Compare Brier on identical test matches. | `test_constant_comparison_uses_identical_test_matches` | proven | T. Train rate 0.4272394935 gives test Brier 0.2417500361 and AUC 0.5. The Brier reductions are 0.0030369184 for A and 0.0012016936 for B. |
| Constant | Distinguish full-sample arithmetic from test error. | `test_constant_comparison_uses_identical_test_matches` | proven | T. Full rate 0.4228638057 gives 0.2440500075 on the full sample and 0.2415914218 on test. The test rate is 0.4069271514. |
| Full refit | Recreate every fit, trial and remaining diagnostic in the metrics file. | `test_reported_auc_and_brier_can_be_reproduced` | not proven | T, S. The replay checks test AUC, test Brier and mean edge only. I did not import or execute the training script. |

## Coverage and scope

The raw result reader found 65 files with complete results (T). It excludes the separate shots export.
The `raw_all` folders cover seasons `2526` and `2627` (R).
Only E1 has older local result CSVs. The July-to-June season start years for E1 are 2004–2009, 2011 and 2013–2026.
The local files do not supply earlier seasons for the other leagues, or MLS or Liga MX results.
Command T prints the uncovered rows by league and season where those fields exist.

The independent history calculation uses the last five matches across venues before each date.
It uses stored order for ties among previous matches. It checks goals, differences, rest, shots, accuracy, corners, fouls, cards and league rates where available.
It excludes proxy rows from the stored feature comparison. The mutation and replay tests cover expected goals and fitted features separately.

## Moves from the training script

Command S identifies the original lines in `src/train_v4.py` and the functions in `src/v4_steps.py`.
The script still controls data access, execution order and artifact writes. Several tests inspect its call arguments as text.

- Lines 75 and 78–100 supply the target, candidate lists, exclusions and coverage threshold.
- Lines 112–115 and 123–143 supply `clean_training_rows` and `engineer_market_features`.
- Lines 158–173 and 179–185 supply `select_model_b_features` and `split_rows`.
- Lines 217–247 supply `tune_elo` and `tune_decay`.
- Lines 253–297 supply `fit_team_features`, including the early fit, final fits and replay.
- Lines 304–331 supply `add_model_b_extra`. Its arguments now include the fitted models.
- Lines 342–349 supply `assemble_model_b_features`.
- Lines 357–376 and 386–389 supply `select_market_features`, `training_medians`, `build_X` and `scale_market`.
- Lines 398–410 supply `normalized_draw_prob`, `market_scores` and the common `scores` calculation.
- Lines 418–419 supply `fit_market`.
- Lines 430–435 and 555–560 supply `calibrate` and the model calls to `scores`.
- Lines 443–494 and 506–532 supply `fit_xgboost` with its trial objective and `fit_lightgbm`.
- Lines 544–553 supply `select_model_b`.
- Lines 570 and 687 supply `edge` and `constant_forecast`.

## Commands

Run each block from the repository root. T prints the expected exceptions so that a test setup error cannot silently serve as evidence.
The focused run gave 99 tests, 34 expected failures and 10 skips. All expected exceptions were assertion failures.

### T — Test evidence

```sh
source .venv/bin/activate && TRUTH_COUNTS=1 python - <<'PY'
import unittest
class Evidence(unittest.TextTestResult):
    def addExpectedFailure(self, test, err):
        self.stream.writeln(f"{test.id()} {err[0].__name__}: {err[1]}")
        super().addExpectedFailure(test, err)
names = "raw_matches target feature_time split_and_fit reported_metrics data_files".split()
suite = unittest.defaultTestLoader.loadTestsFromNames(["tests.test_" + name for name in names])
result = unittest.TextTestRunner(resultclass=Evidence, verbosity=2).run(suite)
print("expected", len(result.expectedFailures), "skipped", len(result.skipped))
assert result.wasSuccessful()
assert all("AssertionError" in tb for _, tb in result.expectedFailures)
PY
```

### S — Source and reference evidence

```sh
git show 4e9259a7e6527ea3a7caf70e7b7b300928a30393:src/train_v4.py | nl -ba
cat src/v4_steps.py src/history.py src/predict_v4.py
cat tests/test_reported_metrics.py tests/test_target.py tests/test_feature_time.py
cat models/v4/v4_metrics.json models/v4/v4_paths.json
ls -l models/v4/ data/processed/ data/processed/current/ data/xg/
rg -n 'full-time|B365D|b365d' README.md
rg -n 'Total rows|Spot-check|Leakage' AUDIT_REPORT.md
```

### R — Raw results by season

```sh
find data/raw_all -name '*.csv' | sort
source .venv/bin/activate && python - <<'PY'
from tests.test_data_files import _raw_matches
raw, _ = _raw_matches()
for league, group in raw.groupby("league"):
    print(league, sorted(set(day.year - (day.month < 7) for day in group.Date)))
PY
```

### Full check

```sh
source .venv/bin/activate && python -m unittest discover -s tests
```
