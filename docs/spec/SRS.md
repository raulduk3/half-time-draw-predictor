# Software Requirements Specification

This is a requirements specification. It holds no design and no decision.

## Document control

| Field               | Value                                                                                                                                |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| Product             | Name of the software.                                                                                                                |
| Target version      | The release this document describes.                                                                                                 |
| Scope               | What the software covers and what it does not.                                                                                       |
| Authority           | This document decides what the software does. Where code and this document disagree, one is wrong; say which, with evidence.         |
| Companion documents | [SDD.md](SDD.md) states how each requirement is met.                                                                                 |
| Change control      | Only the owner's word changes a sentence. A change edits the exact lines. Git records the change. No decision record is written.     |

## Normative language

- `MUST` states a requirement.
- `MUST NOT` states a prohibition.
- Only the capitals make a requirement, and they occur only in a requirement sentence. A proposal that is not decided does not appear here. It is a question for the owner, or a task for the person who answers it.

## Conventions

- The first chapter holds the system requirements: what the whole system is and does. Each is a `**XX-nn.**` line with the comment `<!-- id: SYS-XX-nn -->`.
- Each other section names one system requirement as its owner, in a comment below its heading: `<!-- section: SRS-2 | sys: SYS-XX-nn -->`.
- Each requirement is one sentence on a `**XX-nn.**` line: a two-letter area code and a two-digit number. The sentence has `MUST` or `MUST NOT` one time, and it has 25 words or less.
- A trace comment follows it: `<!-- id: SRS-XX-nn | sdd: SDD-x.y.z -->`. The SDD item that it names also names the requirement.
- Bullets follow the trace comment. Use only these parts: `Actor`, `Behavior`, `Observable`, `On failure`, `Verified by` and `Limits`. `Verified by` is necessary.
- A requirement names no file, no function and no table. Those names belong to the SDD.
- The document holds no status. An item with a known gap cites the task in `docs/tasks/` (or the issue) that carries the work: `gap: #N` in its trace comment.

Example, not part of the specification:

```text
**XX-01.** When a request carries no credential, the service MUST reject the request.
<!-- id: SRS-XX-01 | sdd: SDD-1.1.1 | gap: #12 -->

- Actor: a client that sends a request.
- Behavior: the service rejects the request before any work is done.
- Observable: the response status is 401 and the body names the missing credential.
- On failure: the rejection is logged once with the request id.
- Verified by: a test that sends a request with no credential and checks the response.
- Limits: the rejection is returned within 100 ms.
```

## 1. System requirements

No system requirements yet. The first changes that the owner accepts add them here.

**PR-01.** The predictor MUST estimate the probability of a level score at half-time from full-time odds and from team statistics.
<!-- id: SYS-PR-01 -->

**EV-01.** The evaluation MUST compare each forecast with the baselines on the same matches and state the uncertainty of each difference.
<!-- id: SYS-EV-01 -->

**EX-01.** An experiment MUST freeze each choice on validation matches before it replays the test matches.
<!-- id: SYS-EX-01 -->

**BT-01.** A replay of stakes MUST use only verified half-time prices from before the kickoff.
<!-- id: SYS-BT-01 -->

**DA-01.** The form, the rolling statistics and the match history of a fixture MUST use only results from before the date of the fixture.
<!-- id: SYS-DA-01 -->

## PR. Prediction
<!-- section: SRS-PR | sys: SYS-PR-01 -->

**PR-02.** When the predictor starts, the predictor MUST load the saved models and the newest match history of the machine.
<!-- id: SRS-PR-02 | sdd: SDD-1.1 -->

- Actor: a person or a script that starts a prediction, a scan or a picks report.
- Behavior: the history is the file of the local update. With no local update it is the dataset with expected goals, and then the supplied history.
- On failure: with no paths file of the models, the predictor stops and names the training command.
- Verified by: a test that loads the supplied models and reads the form of two teams.

**PR-03.** The predictor MUST compute the form of a team from the five last matches of that team before the date of the fixture.
<!-- id: SRS-PR-03 | sdd: SDD-1.1 -->

- Behavior: the form holds the mean half-time goals for and against, the days since the last match and the mean of each match statistic. A home team and an away team get separate names for their values.
- Behavior: a match on the date of the fixture or after it is not used.
- Verified by: a test that reads the form of a home team and an away team; a test that gives a history with later results and compares the form.

**PR-04.** When a fixture has no value for a feature, the predictor MUST use the median of that feature in the training data.
<!-- id: SRS-PR-04 | sdd: SDD-1.1 -->

- Behavior: this applies to each of the two models. A feature with no median gets the value zero.
- Verified by: a read of the code. No test proves this rule.

**PR-05.** When a team name is not a stored name, the predictor MUST use the stored name that is the nearest match.
<!-- id: SRS-PR-05 | sdd: SDD-1.2 -->

- Behavior: a name with a club suffix matches the stored name without it, when one stored name is equal to the rest.
- On failure: with no stored name near enough, the team has no form, and its features get the medians.
- Verified by: a test with two names that have a club suffix.

**PR-06.** The market estimate MUST be the reciprocal of the full-time draw odds, divided by the sum of the three reciprocals.
<!-- id: SRS-PR-06 | sdd: SDD-1.3 -->

- Behavior: the three odds are the full-time odds for the home win, the draw and the away win. The three shares add to one.
- On failure: the predictor refuses odds that are not finite or not greater than 1.
- Verified by: a test that adds the three shares; a test with hand values.

**PR-07.** The predictor MUST report the difference between its two calibrated estimates, computed before it rounds the estimates.
<!-- id: SRS-PR-07 | sdd: SDD-1.3 -->

- Behavior: the difference is the estimate from the odds minus the estimate from the team statistics. The result gives each estimate with four decimal places.
- Verified by: a test with two estimates whose rounded difference is not the difference of the rounded estimates.

## SC. Scan and picks
<!-- section: SRS-SC | sys: SYS-PR-01 -->

**SC-01.** The scanner MUST read from the fixture feed only the fixtures that start after the present time.
<!-- id: SRS-SC-01 | sdd: SDD-2.1 -->

- Behavior: a fixture of a past date is left out. For a fixture of today with a kickoff time, the scanner compares the kickoff with the time in the United Kingdom.
- Behavior: a row with a date that the scanner cannot read is left out. The division and the referee of a row stay with the fixture.
- Verified by: a test with four rows of one day and a fixed clock.

**SC-02.** The scanner MUST take the three odds of a fixture from one bookmaker that gives all three.
<!-- id: SRS-SC-02 | sdd: SDD-2.1 -->

- Behavior: a fixture with no complete set of finite odds from one bookmaker is left out. The scanner accepts a feed in UTF-8 or in Latin-1.
- Verified by: a test with rows that have a set with a gap, a set with an infinite value and one complete set.

**SC-03.** When the download of the fixture feed fails, the scanner MUST give an empty result and write the error to the error output.
<!-- id: SRS-SC-03 | sdd: SDD-2.1 -->

- Observable: in the JSON form the output is an empty list. No example match is in the output.
- Verified by: a test with a download that fails.

**SC-04.** When the user gives a fixtures file, the scanner MUST read the fixtures from that file and leave out each past date.
<!-- id: SRS-SC-04 | sdd: SDD-2.1 -->

- Behavior: the date column is optional and has the form year-month-day or day/month/year. A fixture with no date gets the date of today.
- Observable: in the JSON form each date is a text in the form year-month-day.
- Verified by: a test with a file that has one past date and one later date.

**SC-05.** With the demo option, the scanner MUST use its five example matches and call no service.
<!-- id: SRS-SC-05 | sdd: SDD-2.1 -->

- Behavior: the example matches are in the output only with this option. The filters of the scanner apply to them.
- Verified by: a test that fails on each call of the odds service.

**SC-06.** The scanner MUST show only the fixtures whose difference is equal to the minimum difference or more.
<!-- id: SRS-SC-06 | sdd: SDD-2.2 -->

- Behavior: the default minimum is zero. One option sets the minimum, and one option shows each fixture, also with a negative difference.
- Verified by: a test with a minimum of 1, which gives an empty result, in the JSON form and in the text form.

**SC-07.** When the odds service fails, the scanner MUST still give the prediction of each fixture.
<!-- id: SRS-SC-07 | sdd: SDD-2.2 -->

- Behavior: the scanner asks the odds service only when the key of the service is in the environment. It adds the half-time odds to each matched fixture. The inputs of the models do not change.
- On failure: the error goes to the error output.
- Verified by: a test with a service that fails.

**SC-08.** The picks report MUST add the league statistics, the five last results of each team and the previous meetings to each pick.
<!-- id: SRS-SC-08 | sdd: SDD-2.3 -->

- Behavior: the report holds the fixtures of the feed whose difference is its minimum or more. Its default minimum is 0.01.
- Observable: the report has no value that the JSON form cannot hold.
- Verified by: a test that builds the report for one fixture of the feed.

## TR. Training steps
<!-- section: SRS-TR | sys: SYS-PR-01 -->

**TR-01.** The training MUST split the match rows in their order into 70 percent training, 15 percent validation and 15 percent test rows.
<!-- id: SRS-TR-01 | sdd: SDD-3.1 -->

- Behavior: the split is by the number of rows, not by the date.
- Limits: the matches of one date can be on the two sides of a cut. Two tests show this, and they stay as expected failures.
- Verified by: a read of the code; the tests of the medians and the scale use this split.

**TR-02.** The training MUST compute the medians and the scale of the features from the training rows only.
<!-- id: SRS-TR-02 | sdd: SDD-3.1 -->

- Behavior: a value of a validation row or a test row changes no median and no scale.
- Verified by: a test that puts extreme values into the other rows and compares the medians; a test that does the same for the scale.

**TR-03.** The training MUST fit each estimator on the training rows and their results only.
<!-- id: SRS-TR-03 | sdd: SDD-3.2 -->

- Behavior: this applies to the estimator of the odds model and to the two candidates of the team statistics model.
- Verified by: a test that reads the rows that each fit receives.

**TR-04.** The training MUST tune the rating step and the decay of the team models inside the training rows.
<!-- id: SRS-TR-04 | sdd: SDD-3.2 -->

- Behavior: each tuning fits on the first part of the training rows and scores on the rest of them. No validation row and no test row is used.
- Verified by: a test that reads the rows of each fit and of each score of the tuning.

**TR-05.** The training MUST select the team statistics model by its validation score and use no test row for the selection.
<!-- id: SRS-TR-05 | sdd: SDD-3.2 -->

- Behavior: the two candidates stop early on the validation rows. The candidate with the higher validation score is the model.
- Verified by: a test that reads the rows of the early stop and changes the test results.

**TR-06.** The training MUST fit each calibrator on the validation rows only.
<!-- id: SRS-TR-06 | sdd: SDD-3.3 -->

- Behavior: each of the two models has one calibrator. A calibrated estimate is not below 0.01 and not above 0.99.
- Limits: the validation rows serve the selection and the calibration. One test shows this, and it stays as an expected failure.
- Verified by: a test that changes the test estimates and compares the calibrator.

**TR-07.** The training MUST compute each reported score from the test results and the calibrated estimates of the same matches.
<!-- id: SRS-TR-07 | sdd: SDD-3.3 -->

- Behavior: the scores are the area under the curve and the Brier score. The market estimate is scored on the test matches with valid odds. The constant estimate is the rate of the training results.
- Verified by: tests with hand values for the two scores, for the market estimate and for the constant estimate; a test that reads the arguments of the score calls.

**TR-08.** The fit of the team goal model MUST use the exact gradient of its loss.
<!-- id: SRS-TR-08 | sdd: SDD-3.4 -->

- Observable: the gradient agrees with the finite differences of the loss for three values of the dependence parameter.
- Verified by: a test of the gradient; a test that fits the supplied history of one league with no numeric warning.

## UP. Data update
<!-- section: SRS-UP | sys: SYS-DA-01 -->

**UP-01.** The data update MUST add each new match of the season files to the local history one time.
<!-- id: SRS-UP-01 | sdd: SDD-4.1 -->

- Behavior: a match is new when the history does not hold its league, its date and its two teams. A result that arrives late, with an earlier date than the last stored match, is added also.
- Behavior: the update reads the files from the last recorded season of each league to the present season. A row with an incomplete score is not added.
- Verified by: a test with a late result, a row that occurs two times, a row with no score and a new season.

**UP-02.** When a downloaded season file is not a result table, the data update MUST keep the stored file of that season.
<!-- id: SRS-UP-02 | sdd: SDD-4.1 -->

- Behavior: an answer that says that the file did not change keeps the stored file and counts as no update.
- On failure: when no league gives a result table or an answer of no change, the update stops with an error.
- Verified by: a test with an answer that is an error page, and with an answer of no change.

**UP-03.** The data update MUST write the updated history to the local folder and leave the supplied history unchanged.
<!-- id: SRS-UP-03 | sdd: SDD-4.2 -->

- Behavior: a full update builds the local history again from the supplied history and the season files.
- Verified by: a test that compares the bytes of the supplied history before and after a full update.

**UP-04.** When the user defers the refit of the team models, the next normal data update MUST refit them one time.
<!-- id: SRS-UP-04 | sdd: SDD-4.2 -->

- Behavior: an update with the option to defer runs no refit. A second normal update with no new match runs no second refit.
- Verified by: a test with one deferred update and two normal updates.

**UP-05.** The dataset builder MUST keep each raw match that has a date, two teams and a half-time score, with its recorded values unchanged.
<!-- id: SRS-UP-05 | sdd: SDD-4.3 -->

- Behavior: a row with no value in one of these fields, or with a date that the builder cannot read, is left out. A file that lacks a required column gives no row, and the builder counts it as skipped.
- Verified by: a test with three valid rows, six invalid rows and one file with no required column.

**UP-06.** The data update MUST give each new match the same result, target and odds values as the dataset builder gives.
<!-- id: SRS-UP-06 | sdd: SDD-4.3 -->

- Verified by: a test that compares the rows of an update with the rows of the builder for the same raw matches.

**UP-07.** The data update MUST compute the form of a new match from the earlier half-time scores of each team at home and away.
<!-- id: SRS-UP-07 | sdd: SDD-4.3 -->

- Behavior: the form of a team uses its matches at the two venues. The score of the new match itself is not used.
- Verified by: a test with three matches of two teams and hand values.

**UP-08.** The market features of a match MUST be the logarithm of each recorded price and the spread of the recorded draw prices.
<!-- id: SRS-UP-08 | sdd: SDD-4.4 -->

- Behavior: the recorded prices stay unchanged. The spread uses each bookmaker that has a draw price and ignores a missing price.
- Verified by: a test that compares each feature with hand values and compares the table before and after.

## DA. Data truth
<!-- section: SRS-DA | sys: SYS-DA-01 -->

**DA-02.** The target of a match MUST be 1 when its two half-time scores are equal and 0 when they differ.
<!-- id: SRS-DA-02 | sdd: SDD-5.1 -->

- Behavior: the full-time score does not change the target. Each of the four code paths that make a target gives the same value for the same scores.
- Verified by: a test that changes the full-time scores; a test that compares the four paths.

**DA-03.** The reader of the season results and the fit of the referee values MUST leave out each match with an incomplete half-time score.
<!-- id: SRS-DA-03 | sdd: SDD-5.1 -->

- Verified by: a test of the reader and a test of the referee fit, each with complete and incomplete rows.

**DA-04.** The training rows MUST hold no match that has only a full-time score.
<!-- id: SRS-DA-04 | sdd: SDD-5.1 -->

- Behavior: the records of two leagues have only full-time scores. Such a match updates the ratings of its two teams and gives no training estimate. The team goal model of such a league multiplies the full-time goals by a fixed factor.
- Verified by: a test of the training rows; a test of the ratings; a test of the team goal model with three leagues.

**DA-05.** The form, the rest days and the rolling statistics of a match MUST use only results from before the date of that match.
<!-- id: SRS-DA-05 | sdd: SDD-5.2 -->

- Behavior: the rolling expected goals of a match use no value of that match and no value of a later date. The merge of the expected goals source follows the same rule.
- Verified by: tests that change the result of one match and compare the features of that date and of earlier dates.

**DA-06.** The league rate of a match MUST use only results of its league from more than 30 days before the match.
<!-- id: SRS-DA-06 | sdd: SDD-5.2 -->

- Behavior: a league with fewer than 50 such results has no rate. The predictor and the dataset builder give the same rate.
- Verified by: a test with 115 matches of one league that changes results inside and outside the 30 days.

**DA-07.** The rating of a team for a match MUST NOT use the result of that match or a result of a later date.
<!-- id: SRS-DA-07 | sdd: SDD-5.2 -->

- Behavior: the team goal model with a fixed decay follows the same rule for the matches that it does not fit.
- Verified by: a test that changes the result of one match and compares the ratings before and after it; a test of the team goal model with a fixed decay.

**DA-08.** The supplied history and the local history MUST hold each match one time, with a target that agrees with its half-time scores.
<!-- id: SRS-DA-08 | sdd: SDD-5.3 -->

- Behavior: no match of a stored history has a date after the last result of the raw season files. The three market shares of a stored match add to one.
- Verified by: one test class for each stored history file.

**DA-09.** The saved models MUST reproduce the reported test scores on the test matches that the supplied history gives.
<!-- id: SRS-DA-09 | sdd: SDD-5.3 -->

- Behavior: the replay gives the reported number of rows and the reported period of each partition, the reported feature lists, and the reported scores of the two models, of the market estimate and of the constant estimate.
- Verified by: tests that build the partitions again and compare each number with the saved metrics file.

## EV. Evaluation
<!-- section: SRS-EV | sys: SYS-EV-01 -->

**EV-02.** The evaluation MUST refuse a match table that is not valid and partitions that share a match.
<!-- id: SRS-EV-02 | sdd: SDD-6.1 -->

- Behavior: a table is not valid when it is empty, lacks a necessary column, or has a value that is no date, no result or no probability.
- Behavior: two partitions that share a date are accepted, and the evaluation records the shared date.
- Verified by: a test with one invalid value for each field; a test with a shared match and a shared date.

**EV-03.** The evaluation MUST make each baseline forecast from the training rows and the validation rows only.
<!-- id: SRS-EV-03 | sdd: SDD-6.1 -->

- Behavior: the constant baseline is the rate of the training results. The league baseline is the rate of the training results of the league, and the evaluation counts each test match of a league with no training result.
- Behavior: the market baseline is the full-time market share, calibrated on the validation rows and kept from 0.01 to 0.99.
- Verified by: tests with hand values for each baseline; a test that changes the test results and compares the baselines.

**EV-04.** The evaluation MUST compute the area under the curve, the Brier score, the log loss and the calibration bins of each forecast.
<!-- id: SRS-EV-04 | sdd: SDD-6.2 -->

- Behavior: two equal estimates count as half a pair for the area under the curve. The calibration has ten bins, and a bin with no match has no value.
- Verified by: a test with hand values for each of the four measures.

**EV-05.** The evaluation MUST score each forecast of a group on the same matches.
<!-- id: SRS-EV-05 | sdd: SDD-6.2 -->

- Behavior: the groups are the whole test period, its seasons and the matches after the last validation date. A season label of the input stays; a match with no label gets the season of its date.
- Verified by: a test that compares the matches of each forecast in each group; a test of the season labels.

**EV-06.** The evaluation MUST give each score and each difference a percentile interval from paired resamples of the test matches.
<!-- id: SRS-EV-06 | sdd: SDD-6.3 -->

- Behavior: each resample gives each forecast the same matches. A fixed seed gives the same resamples again.
- Behavior: where a score has no value in a resample, the interval states the number of resamples with a value.
- Verified by: a test with three explicit resamples; a test of the interval with hand values; a test with two equal seeds and one different seed.

**EV-07.** The evaluation MUST compare each model with the best baseline of each metric and label the difference.
<!-- id: SRS-EV-07 | sdd: SDD-6.3 -->

- Behavior: the best baseline is the one with the best value in the direction of the metric; equal baselines are all named.
- Behavior: the label is `better` or `worse` in the direction of the metric, and `no difference shown` when the interval holds zero.
- Verified by: tests of the best baseline, of the paired differences and of the labels.

**EV-08.** The evaluation report MUST hold, for each group, each metric, the calibration table, the comparisons and the command of the run.
<!-- id: SRS-EV-08 | sdd: SDD-6.3 -->

- Verified by: a test that makes the report from a sample table and reads its parts.

## EX. Candidate experiments
<!-- section: SRS-EX | sys: SYS-EX-01 -->

**EX-02.** The candidate inputs MUST accept only a match with a valid date, complete scores and valid prices.
<!-- id: SRS-EX-02 | sdd: SDD-7.1 -->

- Behavior: each source row is accepted or rejected one time. A rejected row has one reason.
- Verified by: a test with two valid matches and one row for each reason.

**EX-03.** The three periods of an experiment MUST share no date.
<!-- id: SRS-EX-03 | sdd: SDD-7.1 -->

- Behavior: the cut is at the start of a date, so that each match of one date is in one period.
- Verified by: a test with matches just before and just after each cut.

**EX-04.** The features of a candidate MUST use only fixtures from before the quote time of the match.
<!-- id: SRS-EX-04 | sdd: SDD-7.2 -->

- Behavior: this applies to the values of each team and of each league. A league with no earlier result gets fixed neutral values.
- Behavior: a change of a result changes only the features of later matches, and it changes no estimate of an earlier match.
- Verified by: tests with hand values for the team values and the league values; a test that changes later results.

**EX-05.** The features of a candidate MUST be equal for a set of matches and for one match of that set.
<!-- id: SRS-EX-05 | sdd: SDD-7.2 -->

- Behavior: the features hold no score and no target of the match.
- Verified by: a test that compares the features and the estimates of the two paths.

**EX-06.** Each candidate MUST fit its transformations on its training rows only.
<!-- id: SRS-EX-06 | sdd: SDD-7.2 -->

- Behavior: a price of a held-out match changes no spline knot. A training row with no complete half-time score stops the fit.
- Verified by: a test that adds held-out prices outside the range of the training prices.

**EX-07.** Each candidate MUST make its estimate from the market shares of the three full-time prices of the match.
<!-- id: SRS-EX-07 | sdd: SDD-7.2 -->

- Behavior: the estimate of the first candidate rises with the market share of the draw. The league adjustment of the second candidate is smaller for a league with few matches, and a league that the fit did not see gets none.
- Behavior: the favourite gap and its direction come from the shares of the home win and the away win. The fourth candidate adds the chance of a draw with goals to the chance of a half with no goal.
- Verified by: four tests with hand values.

**EX-08.** An experiment MUST choose the setting of each candidate and the primary candidate from the validation matches only.
<!-- id: SRS-EX-08 | sdd: SDD-7.3 -->

- Behavior: the measure is the Brier score. An estimate that is no probability stops the choice.
- Verified by: a test with three candidates and hand values.

**EX-09.** An experiment MUST NOT write over a saved model, a selection or a replay.
<!-- id: SRS-EX-09 | sdd: SDD-7.3 -->

- On failure: a second selection or a second replay stops with an error. A saved model whose content changed after the selection is refused.
- Verified by: a test that saves a model two times and loads it with a wrong digest.

**EX-10.** The replay MUST give each candidate the same matches as the reference forecast.
<!-- id: SRS-EX-10 | sdd: SDD-7.3 -->

- On failure: the replay stops when the fixtures of a candidate and of the reference differ.
- Verified by: a test that puts two candidate estimates beside the reference in a different order.

## BT. Price replay
<!-- section: SRS-BT | sys: SYS-BT-01 -->

**BT-02.** The quote matcher MUST accept a half-time price only for one identified fixture, with a quote from before the kickoff.
<!-- id: SRS-BT-02 | sdd: SDD-8.1 -->

- Behavior: each source row is accepted or rejected one time, and a rejected row has one reason. The reasons include an event that occurs two times, a quote at or after the kickoff, an old quote, a price that is not valid and a fixture that is not found or not unique.
- Behavior: the matcher uses no forecast and no result.
- Verified by: a test with one accepted quote; a test with one row for each reason; a test that adds the numbers of the local quote files.

**BT-03.** The replay MUST place one unit on a match only when the estimate multiplied by the half-time draw price is greater than 1.
<!-- id: SRS-BT-03 | sdd: SDD-8.2 -->

- Behavior: each stake is one unit. The units are hypothetical.
- On failure: a value that is no probability, or a price that is not greater than 1, stops the replay.
- Verified by: a test with four pairs of an estimate and a price.

**BT-04.** The replay MUST settle each stake on the half-time score at the recorded half-time draw price.
<!-- id: SRS-BT-04 | sdd: SDD-8.2 -->

- Behavior: a level half-time score pays the price minus 1. A different score loses the unit. A match with no complete half-time score is left out.
- Behavior: a second result pays 98 percent of each win, with the same stakes.
- Verified by: a test with three events and hand values.

**BT-05.** The replay MUST add the results of one kickoff date before it computes the return and the drawdown.
<!-- id: SRS-BT-05 | sdd: SDD-8.3 -->

- Behavior: the order of the fixtures of one date does not change the drawdown. The return is the net result divided by the stakes.
- Verified by: a test with a hand ledger.

**BT-06.** The replay MUST compare each forecast with the market forecast on the same dates and events, with resamples of whole dates.
<!-- id: SRS-BT-06 | sdd: SDD-8.3 -->

- On failure: a forecast with different dates or events stops the comparison.
- Verified by: a test with explicit resamples and hand values for the difference and its interval.
