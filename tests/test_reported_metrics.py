import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src import v4_steps as steps
from src.predict_v4 import V4Predictor


class ReportedMetrics(unittest.TestCase):
    def test_market_probabilities_sum_to_one(self):
        odds = pd.DataFrame([[2., 3., 4.], [9., 2., 5.]], columns=["B365H", "B365D", "B365A"])
        components = []
        for col in odds:
            rotated = odds.rename(columns={col: "B365D", "B365D": col})
            components.append(steps.normalized_draw_prob(rotated))
        np.testing.assert_allclose(np.sum(components, axis=0), 1, atol=1e-14, rtol=0)
