import unittest

from src import prematch


class PreMatchTests(unittest.TestCase):
    def test_market_update(self):
        # Reciprocal prices sum to 1 and 7/6. The draw shares are 1/4 and 2/7.
        first = {"ht_1x2": [2, 4, 4]}
        second = {"ht_1x2": [2, 3, 3]}
        self.assertIsNone(prematch.market_update([first])["change_pp"])
        result = prematch.market_update([first, second])
        self.assertEqual(result["previous_ht_draw"], .25)
        self.assertAlmostEqual(result["ht_draw"], 2 / 7)
        self.assertAlmostEqual(result["change_pp"], 100 / 28)
