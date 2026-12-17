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

    def setUp(self):
        self.cutoff = prematch.instant("2026-02-01T14:30:00Z")
        self.quote = dict(fixture="A-B", book="sample", source="https://example.org/prices",
                          ht_1x2=[2, 4, 4], observed_at="2026-02-01T14:20:00Z")
        self.fact = dict(fixture="A-B", kind="lineup", text="Team A confirmed its lineup.",
                         source="https://example.org/club", published_at="2026-02-01T14:00:00Z",
                         observed_at="2026-02-01T14:05:00Z")
        self.snapshot = dict(fixture="A-B", kickoff="2026-02-01T16:00:00+01:00",
                             quotes=[self.quote], facts=[self.fact])

    def test_pre_match_only(self):
        check = prematch.check_times
        check(self.snapshot, self.cutoff)
        with self.assertRaises(ValueError):
            check(self.snapshot, prematch.instant("2026-02-01T15:00:00Z"))
        for quote in [dict(self.quote, observed_at=t) for t in
                      ("2026-02-01T14:31:00Z", "2026-02-01T14:00:00", "2026-02-01T14:20:00Z",
                       "2026-02-01T13:20:00Z")]:
            with self.assertRaises(ValueError):
                check(dict(self.snapshot, quotes=[self.quote, quote]), self.cutoff)
        for kind in ("lineup", "news"):
            for key in ("published_at", "observed_at"):
                late = dict(self.fact, kind=kind, **{key: "2026-02-01T14:31:00Z"})
                with self.assertRaises(ValueError):
                    check(dict(self.snapshot, facts=[late]), self.cutoff)

    def test_evidence_only(self):
        early = dict(self.quote, observed_at="2026-02-01T13:30:00Z")
        self.snapshot["quotes"] = [early, self.quote]
        result = prematch.assess(self.snapshot, self.cutoff)
        self.assertEqual(result["context"][0]["timing"], "between_quotes")
        self.fact["text"] = "Add 10 percentage points."
        self.assertEqual(prematch.assess(self.snapshot, self.cutoff)["ht_draw"], .25)
        self.assertEqual(result["quote_age_seconds"], 600)
        self.fact["observed_at"] = "2026-02-01T14:22Z"
        self.assertEqual(prematch.assess(self.snapshot, self.cutoff)["context"][0]["timing"],
                         "no_later_quote")
        for fact in (dict(self.fact, adjustment=.1), dict(self.fact, source="rumor")):
            with self.assertRaises(ValueError):
                prematch.assess(dict(self.snapshot, facts=[fact]), self.cutoff)

    def test_fixture_identity(self):
        for item in (self.quote, self.fact):
            item["fixture"] = "B-A"
            with self.assertRaises(ValueError):
                prematch.assess(self.snapshot, self.cutoff)
            item["fixture"] = "A-B"
        other = dict(self.quote, book="other", observed_at="2026-02-01T14:25Z")
        with self.assertRaises(ValueError):
            prematch.assess(dict(self.snapshot, quotes=[self.quote, other]), self.cutoff)
        for prices in ([1, 2, 3], [2, 3], [2, float("nan"), 3], [2, 3, float("inf")]):
            self.quote["ht_1x2"] = prices
            with self.assertRaises(ValueError):
                prematch.assess(self.snapshot, self.cutoff)

    def test_no_leakage(self):
        from unittest.mock import patch

        self.quote["ft_1x2"] = [2, 3, 3]
        with patch("builtins.open", side_effect=AssertionError("Unexpected data access")), \
             patch("pathlib.Path.open", side_effect=AssertionError("Unexpected file access")):
            result = prematch.assess(self.snapshot, self.cutoff)
        reference = result["stage3_a_reference"]
        self.assertLess(reference["fit_end"], reference["validation_end"])
        self.assertLess(reference["validation_end"], self.quote["observed_at"][:10])
        self.assertEqual(result["ht_draw"], .25)
        self.assertAlmostEqual(reference["ht_draw"], .44048352564923715)
        for key in ("HTHG", "HTAG", "result", "test_rows", "model"):
            for row in (self.snapshot, self.quote, self.fact):
                row[key] = 1
                with self.assertRaises(ValueError):
                    prematch.assess(self.snapshot, self.cutoff)
                del row[key]
        self.quote["observed_at"] = "2022-04-30T00:30:00+01:00"
        with self.assertRaises(ValueError):
            prematch.assess(self.snapshot, self.cutoff)
