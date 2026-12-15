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

