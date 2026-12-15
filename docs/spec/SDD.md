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
