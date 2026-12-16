import unittest

import numpy as np
import pandas as pd

from src import scoreless as s


class ScorelessTests(unittest.TestCase):
    def test_scoreless_target(self):
        games = pd.DataFrame({"HTHG": [0, 1, 0, 2], "HTAG": [0, 1, 1, 0], "FTHG": 3})
        np.testing.assert_array_equal(s.target(games), [1, 0, 0, 0])
        for bad in (np.nan, -1, .5, np.inf):
            with self.assertRaises(ValueError):
                s.target(games.assign(HTAG=bad))
