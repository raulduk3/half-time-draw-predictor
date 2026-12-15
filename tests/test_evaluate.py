"""Hand calculations for the paired half-time forecast evaluation."""

import math
import unittest

import numpy as np
import pandas as pd

from src import evaluate as ev


def tables():
    def part(prefix, date, outcomes):
        return pd.DataFrame({
            "match": [prefix + str(i) for i in range(4)],
            "date": pd.date_range(date, periods=4),
            "league": ["X", "X", "Y", "Y"],
            "result": outcomes,
        })

    train = part("r", "2020-01-01", [1, 0, 0, 0])
    validation = part("v", "2021-01-01", [0, 1, 0, 1])
    validation["market"] = [.2, .3, .4, .5]
    test = part("t", "2022-06-29", [1, 0, 1, 0])
    test["market"] = [.1, .3, .4, .6]
    test["A"] = [.9, .6, .3, .3]
    test["B"] = [.5, .5, .5, .5]
    return train, validation, test


class InputTests(unittest.TestCase):
    def test_rejects_invalid_or_unaligned_match_tables(self):
        train, val, test = tables()
        for field, value in [("result", 2), ("result", np.nan), ("date", pd.NaT),
                             ("league", ""), ("match", None), ("match", "t1"),
                             ("market", np.inf), ("A", -.1), ("B", 1.1), ("B", np.nan)]:
            bad = test.copy()
            bad.loc[0, field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                ev.prepare(train, val, bad, ["A", "B"])
        with self.assertRaises(ValueError):
            ev.prepare(train, val, test.drop(columns="B"), ["A", "B"])
        with self.assertRaises(ValueError):
            ev.prepare(train, val, test, ["result"])
        with self.assertRaises(ValueError):
            ev.prepare(train, val, test.assign(date=0), ["A"])
        with self.assertRaises(ValueError):
            ev.prepare(train, val, test, "AB")


    def test_partitions_reject_shared_matches_and_flag_shared_dates(self):
        train, val, test = tables()
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            left, right = (train, val, test)[i], (train, val, test)[j]
            right.loc[0, "match"] = left.match.iloc[0]
            with self.assertRaises(ValueError):
                ev.prepare(train, val, test, ["A"])
            train, val, test = tables()
        val.loc[0, "date"] = train.date.max()
        test.loc[0, "date"] = val.date.max()
        data = ev.prepare(train, val, test, ["A"])
        self.assertEqual(data.overlaps, {"train/validation": "2020-01-04",
                                         "validation/test": "2021-01-04"})
        test.loc[0, "date"] = train.date.min()
        with self.assertRaises(ValueError):
            ev.prepare(train, val, test, ["A"])

    def test_constant_uses_only_train_results(self):
        train, val, test = tables()
        data = ev.prepare(train, val, test, ["A"])
        self.assertEqual(data.constant, .25)
        val["result"] = 1
        test["result"] = 1
        self.assertEqual(ev.prepare(train, val, test, ["A"]).constant, .25)

    def test_league_rates_use_train_results_and_flag_unknown_leagues(self):
        train, val, test = tables()
        test.loc[3, "league"] = "Z"
        rates, missing = ev.prepare(train, val, test, ["A"]).league_rates()
        np.testing.assert_array_equal(rates, [.5, .5, 0, .25])
        self.assertEqual(missing, 1)

    def test_market_probability_matches_reciprocal_odds(self):
        prices = pd.DataFrame({"B365H": [2, 3], "B365D": [4, 3], "B365A": [4, 3]})
        np.testing.assert_allclose(ev.market_probability(prices), [.25, 1/3])
        prices.loc[1, "B365H"] = 1
        with self.assertRaises(ValueError):
            ev.market_probability(prices)

    def test_market_calibration_matches_hand_pooled_validation_rates(self):
        data = ev.prepare(*tables(), ["A"])
        curve = ev.fit_market(data.validation)
        # Two middle results, 1 followed by 0, pool at .5.
        np.testing.assert_allclose(curve.predict([.2, .3, .35, .4, .5]), [0, .5, .5, .5, 1])
        forecasts, _ = ev.forecasts(data)
        np.testing.assert_allclose(forecasts.Market, [.01, .5, .5, .99])

    def test_test_labels_cannot_change_baseline_predictions(self):
        train, val, test = tables()
        before = ev.prepare(train, val, test, ["A"])
        after = ev.prepare(train, val, test.assign(result=1 - test.result), ["A"])
        for data in (before, after):
            predictions, _ = ev.forecasts(data)
            np.testing.assert_array_equal(predictions.Constant, [.25] * 4)
            np.testing.assert_array_equal(predictions.League, [.5, .5, 0, 0])
            np.testing.assert_allclose(predictions.Market, [.01, .5, .5, .99])
            curve = ev.fit_market(data.validation)
            np.testing.assert_allclose(curve.X_thresholds_, [.2, .3, .4, .5])
            np.testing.assert_allclose(curve.y_thresholds_, [0, .5, .5, 1])


class MetricTests(unittest.TestCase):
    def test_auc_matches_hand_ranked_pairs(self):
        # The positive at .9 beats two negatives. The one at .3 ties one.
        negative = np.array([[1, 1, 0]])
        positive = np.array([[1, 0, 1]])
        self.assertEqual(ev.auc(negative, positive)[0], (2 + .5) / 4)
        self.assertEqual(ev.auc(np.array([[2]]), np.array([[2]]))[0], .5)

    def test_brier_matches_mean_squared_errors(self):
        score = ev.brier(np.array([.3, .6, .9]), np.array([[1, 1, 0]]), np.array([[1, 0, 1]]))
        self.assertAlmostEqual(score[0], (.09 + .36 + .49 + .01) / 4)

    def test_log_loss_matches_hand_likelihood_and_endpoints(self):
        p = np.array([0., .25, .75, 1.])
        negative, positive = np.array([[1, 1, 0, 1]]), np.array([[1, 0, 1, 1]])
        upper = 1 - 1e-15
        total = math.log(1e-15) + math.log(1 - upper) + 2 * math.log(upper) + 2 * math.log(.75)
        self.assertAlmostEqual(ev.log_loss(p, negative, positive)[0], -total / 6)
        np.testing.assert_array_equal(p, [0., .25, .75, 1.])

    def test_calibration_bins_include_boundaries_and_empty_bins(self):
        p = np.array([0., .099, .1, .3, .9, 1.])
        negative = np.array([[1, 0, 0, 1, 1, 0]])
        positive = np.array([[0, 1, 1, 0, 0, 2]])
        count, mean, observed = ev.calibration(p, negative, positive)
        np.testing.assert_array_equal(count[0], [2, 1, 0, 1, 0, 0, 0, 0, 0, 3])
        np.testing.assert_allclose(mean[0, [0, 1, 3, 9]], [.0495, .1, .3, 2.9/3])
        np.testing.assert_allclose(observed[0, [0, 1, 3, 9]], [.5, 1, 0, 2/3])
        self.assertTrue(np.isnan(mean[count == 0]).all())
        self.assertTrue(np.isnan(observed[count == 0]).all())


class GroupTests(unittest.TestCase):
    def test_season_labels_preserve_supplied_values_and_fill_gaps(self):
        test = tables()[2]
        test["season"] = ["custom", None, "", "2223"]
        self.assertEqual(ev.seasons(test).tolist(), ["custom", "2122", "2223", "2223"])
        self.assertEqual(ev.seasons(test.drop(columns="season")).tolist(),
                         ["2122", "2122", "2223", "2223"])

    def test_paired_bootstrap_matches_explicit_resamples(self):
        frame = tables()[2]
        ids = np.array([[0, 1, 2, 3], [0, 0, 1, 3], [2, 2, 3, 3]])
        scores = ev.score_samples(frame, ["A", "B"], [ids[:1], ids[1:]])
        np.testing.assert_allclose(scores["A"]["AUC"], [.625, 1., .5])
        np.testing.assert_allclose(scores["A"]["Brier"], [
            (.01 + .36 + .49 + .09)/4, (.02 + .36 + .09)/4, (.49 + .09)/2])
        np.testing.assert_allclose(scores["B"]["AUC"], [.5, .5, .5])
        np.testing.assert_allclose(scores["B"]["Log loss"], [math.log(2)] * 3)
        np.testing.assert_array_equal(scores["A"]["count"][:, 3], [2, 1, 4])
        np.testing.assert_allclose(scores["A"]["observed"][:, 3], [.5, 0, .5])

    def test_groups_cover_the_same_matches_for_every_forecast(self):
        data = ev.prepare(*tables(), ["A", "B"])
        frame, _ = ev.forecasts(data)
        groups = dict(ev.groups(frame, data.overlaps))
        ids = {"Full period": [0, 1, 2, 3], "Season 2122": [0, 1], "Season 2223": [2, 3],
               "League X": [0, 1], "League Y": [2, 3]}
        self.assertEqual(set(groups), set(ids))
        squared = {"Constant": [.5625, .0625, .5625, .0625], "League": [.25, .25, 1, 0],
                   "Market": [.9801, .25, .25, .9801], "A": [.01, .36, .49, .09], "B": [.25]*4}
        for title, positions in ids.items():
            subset = groups[title]
            self.assertEqual(subset.match.tolist(), ["t" + str(i) for i in positions])
            scores = ev.score_samples(subset, list(squared), [np.arange(len(subset))[None, :]])
            for name, errors in squared.items():
                expected = sum(errors[i] for i in positions) / len(positions)
                self.assertAlmostEqual(scores[name]["Brier"][0], expected)
        strict = dict(ev.groups(frame, {"validation/test": "2022-06-29"}))
        self.assertEqual(strict["After validation"]["match"].tolist(), ["t1", "t2", "t3"])


class IntervalTests(unittest.TestCase):
    def test_percentile_intervals_match_hand_interpolation(self):
        # The first value is the point estimate. Four draws span three gaps.
        result = ev.interval([.6, .8, .2, .4, .6])
        self.assertEqual((result.value, result.valid), (.6, 4))
        self.assertAlmostEqual(result.low, .2 + .075 * .2)
        self.assertAlmostEqual(result.high, .8 - .075 * .2)
        frame = tables()[2].assign(A=[.31, .39, .31, .39])
        ids = np.array([[0, 1, 2, 3], [0, 0, 0, 0], [1, 1, 1, 1]])
        scores = ev.score_samples(frame, ["A"], [ids])["A"]
        mean = ev.interval(scores["predicted"][:, 3])
        observed = ev.interval(scores["observed"][:, 3])
        np.testing.assert_allclose([mean.value, mean.low, mean.high], [.35, .312, .388])
        np.testing.assert_allclose([observed.value, observed.low, observed.high], [.5, .025, .975])

    def test_undefined_metrics_report_valid_resample_counts(self):
        frame = tables()[2]
        ids = np.array([[0, 1, 2, 3], [0, 0, 2, 2], [0, 0, 1, 1], [2, 2, 3, 3]])
        scores = ev.score_samples(frame, ["A"], [ids])["A"]
        self.assertTrue(np.isnan(scores["AUC"][1]))
        self.assertEqual(ev.interval(scores["AUC"]).valid, 2)
        self.assertEqual(ev.interval(scores["Brier"]).valid, 3)
        self.assertEqual(ev.interval(scores["observed"][:, 9]).valid, 2)
        empty = ev.interval(scores["observed"][:, 0])
        self.assertEqual(empty.valid, 0)
        self.assertTrue(np.isnan([empty.value, empty.low, empty.high]).all())

    def test_best_baseline_respects_metric_direction_and_ties(self):
        scores = {"Constant": {"AUC": [.5], "Brier": [.25], "Log loss": [.7]},
                  "League": {"AUC": [.5], "Brier": [.23], "Log loss": [.68]},
                  "Market": {"AUC": [.4], "Brier": [.24], "Log loss": [.67]},
                  "A": {"AUC": [.9], "Brier": [.1], "Log loss": [.3]}}
        self.assertEqual(ev.best_baselines(scores, "AUC"), ["Constant", "League"])
        self.assertEqual(ev.best_baselines(scores, "Brier"), ["League"])
        self.assertEqual(ev.best_baselines(scores, "Log loss"), ["Market"])
        for name in ev.BASELINES:
            scores[name]["AUC"] = [np.nan]
        self.assertEqual(ev.best_baselines(scores, "AUC"), [])

    def test_paired_differences_follow_baseline_rank_changes(self):
        scores = {"Constant": {"Brier": np.array([.25, .25, .25])},
                  "League": {"Brier": np.array([.21, .18, .27])},
                  "Market": {"Brier": np.array([.22, .22, .19])},
                  "A": {"Brier": np.array([.20, .20, .21])}}
        fixed, reselected = ev.differences(scores, "A", "Brier")
        # Paired differences +.02 and -.06, versus +.02 and +.02 after reselection.
        np.testing.assert_allclose([fixed.value, fixed.low, fixed.high], [-.01, -.058, .018])
        np.testing.assert_allclose([reselected.value, reselected.low, reselected.high], [-.01, .02, .02])

    def test_difference_labels_include_zero_and_respect_metric_direction(self):
        for low, high in [(-.1, .1), (0, .1), (-.1, 0), (0, 0)]:
            self.assertEqual(ev.verdict(ev.Estimate(0, low, high, 20), "AUC"), "no difference shown")
        higher = ev.Estimate(.1, .00000001, .2, 20)
        lower = ev.Estimate(-.1, -.2, -.03, 20)
        self.assertEqual(ev.verdict(higher, "AUC"), "better")
        self.assertEqual(ev.verdict(higher, "Brier"), "worse")
        self.assertEqual(ev.verdict(lower, "Log loss"), "better")
        self.assertEqual(ev.verdict(lower, "AUC"), "worse")
        self.assertEqual(ev.verdict(ev.Estimate(.1, np.nan, np.nan, 0), "AUC"), "unavailable")

    def test_fixed_seed_reproduces_paired_results(self):
        frame, _ = ev.forecasts(ev.prepare(*tables(), ["A", "B"]))
        one = ev.bootstrap(frame, [*ev.BASELINES, "A", "B"], 100, np.random.default_rng(42))
        two = ev.bootstrap(frame, ["B", "A", *ev.BASELINES], 100, np.random.default_rng(42))
        other = ev.bootstrap(frame, ["A"], 100, np.random.default_rng(43))
        for name in one:
            for key in one[name]:
                np.testing.assert_array_equal(one[name][key], two[name][key])
        self.assertEqual(len(one["A"]["AUC"]), 101)
        self.assertNotEqual(one["A"]["Brier"].tolist(), other["A"]["Brier"].tolist())


class ReportTests(unittest.TestCase):
    def test_report_contains_all_metrics_calibration_and_commands(self):
        result = ev.evaluate(*tables(), ["A", "B"], repeats=60, seed=42)
        text = ev.report(result, "python -m src.evaluate --input sample.csv --models A B --repeats 60")
        self.assertIn("source .venv/bin/activate && python -m src.evaluate --input sample.csv", text)
        self.assertEqual([g.n for g in result.groups], [4, 2, 2, 2, 2])
        for group in result.groups:
            self.assertIn("## " + group.name, text)
            self.assertEqual(len(group.calibration), 50)
            self.assertEqual(len(group.comparisons), 6)
            for name in ("A", "B", "Constant", "League", "Market"):
                self.assertEqual(sum(n for label, _, n, _, _ in group.calibration if label == name), group.n)
                self.assertEqual(set(group.scores[name]), {"AUC", "Brier", "Log loss"})
        self.assertIn("0.625000", text)
        self.assertIn("| Best baseline | Constant, League | Constant | Constant |", text)
        self.assertIn("| Season | 2 | A | Brier |", text)
        self.assertIn("| League | 2 | B | AUC |", text)
        self.assertIn("95%", text)
        self.assertIn("no difference shown", text)
        self.assertEqual(text.count("[0.9, 1.0]"), 25)
        self.assertIn("unavailable", text)
