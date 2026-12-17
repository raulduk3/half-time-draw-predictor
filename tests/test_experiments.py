import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import experiments as exp


class SelectionTests(unittest.TestCase):
    def test_settings_and_primary_model_use_validation_only(self):
        labels = np.array([1, 0, 1, 0])
        trials = {"A": [(1, [.5] * 4), (2, [.75, .25, .75, .25])],
                  "B": [(3, [.75, .25, .75, .25])],
                  "C": [(1, [0, 1, 0, 1])], "D": [(1, [.4] * 4)]}
        selected, primary = exp.choose(labels, trials)
        self.assertEqual(primary, "A")
        self.assertEqual(selected["A"]["setting"], 2)
        self.assertEqual(selected["A"]["brier"], .0625)
        self.assertEqual(selected["C"]["brier"], 1.)
        # Change outcomes after the validation cutoff. The selected rows stay fixed.
        rows = pd.DataFrame({"Date": pd.to_datetime(["2022-04-29"] * 4 + ["2022-04-30"]),
                             "y_ht_draw": [*labels, 0]})
        for outcome in [0, 1]:
            rows.loc[4, "y_ht_draw"] = outcome
            before = exp.before_test(rows, pd.Timestamp("2022-04-30"))
            self.assertEqual(exp.choose(before.y_ht_draw.to_numpy(), trials), (selected, primary))

    def test_experiment_artifacts_round_trip_in_isolation(self):
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(random_state=42).fit([[0], [1], [2], [3]], [0, 0, 1, 1])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "models" / "experiments"
            for name in "ABCD":
                digest = exp.save_model(name, model, root)
                loaded = exp.load_model(name, digest, root)
                np.testing.assert_allclose(loaded.predict_proba([[0], [2]]), model.predict_proba([[0], [2]]))
                self.assertTrue((root / name / "model.pkl").is_file())
                with self.assertRaises(FileExistsError):
                    exp.save_model(name, model, root)
                with self.assertRaises(ValueError):
                    exp.load_model(name, "invalid", root)
            with self.assertRaises(ValueError):
                exp.save_model("../v4", model, root)
            self.assertFalse((root.parent / "v4").exists())

    def test_all_candidates_share_reference_match_ids(self):
        test = pd.DataFrame({"match": ["k2", "k1"], "result": [1, 0], "Model A": [.41, .38]})
        p = pd.DataFrame({"match": ["k1", "k2"], **{name: [.2, .7] for name in exp.NAMES}})
        aligned = exp.attach_candidates(test, p)
        self.assertEqual(aligned.match.tolist(), ["k2", "k1"])
        self.assertEqual(aligned.result.tolist(), [1, 0])
        self.assertEqual(aligned["Model A"].tolist(), [.41, .38])
        for name in exp.NAMES:
            self.assertEqual(aligned["Candidate " + name].tolist(), [.7, .2])
        for bad in (p.iloc[:1], pd.concat([p, p]), p.assign(match=["k1", "unmatched"])):
            with self.assertRaises(ValueError):
                exp.attach_candidates(test, bad)
