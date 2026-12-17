"""Offline checks of each local history, with independent vector calculations.

Set TRUTH_COUNTS=1 to print the row coverage and every measured defect count.
The tests read files only. They do not import the training or update scripts.
"""

from contextlib import redirect_stdout
from functools import lru_cache, wraps
import io
import json
import os
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import v4_steps as steps


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "Legacy": "data/processed/dataset.parquet",
    "Audit": "data/processed/mega_dataset.parquet",
    "Bundled": "data/processed/mega_dataset_v2.parquet",
    "Local": "data/processed/current/matches.parquet",
    "ReportedV3": "data/processed/mega_dataset_v3.parquet",
}
KEY = ["Date", "HomeTeam", "AwayTeam"]
SCORES = ["HTHG", "HTAG", "FTHG", "FTAG"]
PRICE = re.compile(r"^(?:B365|PS|Max|Avg|BW|IW|WH|BFE)C?[HDA]$")
API_PRICES = {"api_draw_mean", "api_draw_max", "api_draw_min",
              "api_draw_sharp", "api_home_mean", "api_away_mean"}


@lru_cache(maxsize=None)
def _dataset(relative):
    frame = pd.read_parquet(ROOT / relative)
    frame["Date"] = pd.to_datetime(frame["Date"])
    return frame.reset_index(drop=True)


def _team_names(values):
    values = values.astype("string").str.strip()
    for bad, good in {"Ãa": "ã", "Ã§": "ç", "Ã©": "é", "Ã¡": "á",
                      "Ã³": "ó", "Ã­": "í", "Ãº": "ú", "Ã¢": "â",
                      "Ã´": "ô", "Ã¨": "è", "Ã¬": "ì", "Ã¹": "ù",
                      "Ã«": "ë"}.items():
        values = values.str.replace(bad, good, regex=False)
    return values


@lru_cache(maxsize=1)
def _raw_matches():
    """Read complete result records, independently of either project parser."""
    paths = sorted((ROOT / "data/raw_all").rglob("*.csv"))
    paths += sorted((ROOT / "data/raw").glob("*.csv"))
    frames, omitted = [], []
    fields = set(KEY + SCORES + ["Div", "league"])
    for path in paths:
        try:
            # usecols also ignores extra trailing fields in the old E1 CSV.
            try:
                raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False,
                                  usecols=lambda name: name in fields or bool(PRICE.fullmatch(name)))
            except UnicodeDecodeError:
                raw = pd.read_csv(path, encoding="latin-1", low_memory=False,
                                  usecols=lambda name: name in fields or bool(PRICE.fullmatch(name)))
        except (ValueError, pd.errors.ParserError) as error:
            omitted.append(f"{path.relative_to(ROOT)}: {error}")
            continue
        if not set(KEY + SCORES).issubset(raw):
            omitted.append(f"{path.relative_to(ROOT)}: no match-result schema")
            continue
        raw["Date"] = pd.to_datetime(raw["Date"], format="mixed", dayfirst=True, errors="coerce")
        for column in ("HomeTeam", "AwayTeam"):
            raw[column] = _team_names(raw[column])
        for column in set(raw) - set(KEY + ["Div", "league"]):
            raw[column] = pd.to_numeric(raw[column], errors="coerce")
        raw = raw.dropna(subset=KEY + SCORES)
        raw["league"] = raw.get("Div", raw.get("league", path.parent.name))
        raw["source"] = str(path.relative_to(ROOT))
        frames.append(raw)
    if not frames:
        raise unittest.SkipTest("No completed raw results in data/raw_all/ or data/raw/")
    return pd.concat(frames, ignore_index=True), omitted


def _prices(frame):
    return [column for column in frame if PRICE.fullmatch(column) or column in API_PRICES]


def _triplet(frame):
    if {"B365H", "B365D", "B365A"}.issubset(frame):
        return frame[["B365H", "B365D", "B365A"]].to_numpy(dtype=float), "B365H/D/A"
    columns = ["log_home_win_odds", "log_draw_odds", "log_away_win_odds"]
    if set(columns).issubset(frame):
        return np.exp(frame[columns].to_numpy(dtype=float)), "exp(stored log odds); original prices absent"
    raise unittest.SkipTest("No stored B365 or log home/draw/away triplet")


def _sample(frame, mask):
    columns = [column for column in ["league"] + KEY if column in frame]
    return frame.loc[mask, columns].head(2).astype(str).to_dict("records")


@lru_cache(maxsize=None)
def _prior_features(relative):
    """Use prefix sums over last five records with dates strictly before each row.

    Both venues enter each team's history. Dates are ascending; stored row order
    resolves ties among historical records. All same-date records are excluded.
    No production feature function supplies the expected values.
    """
    frame = _dataset(relative)
    count = len(frame)
    values = {}
    sides = []
    for side, other, team, prefix in [("H", "A", "HomeTeam", "home"),
                                      ("A", "H", "AwayTeam", "away")]:
        part = pd.DataFrame({"team": frame[team], "Date": frame.Date,
                             "row": np.arange(count), "side": prefix})
        part["gf"] = frame[f"HT{side}G"].to_numpy(float)
        part["ga"] = frame[f"HT{other}G"].to_numpy(float)
        for stat in ("S", "ST", "C", "F", "Y", "R"):
            if side + stat in frame:
                part[stat.lower()] = frame[side + stat].to_numpy(float)
        sides.append(part)
    events = pd.concat(sides, ignore_index=True).sort_values(
        ["team", "Date", "row"], kind="stable").reset_index(drop=True)
    stats = [name for name in ("gf", "ga", "s", "st", "c", "f", "y", "r") if name in events]
    for prefix in ("home", "away"):
        for name in ["gf_r5", "ga_r5", "gd_r5", "days_since_last"]:
            values[f"{prefix}_{name}"] = np.full(count, np.nan)
        for stat in stats[2:]:
            for venue in ("h", "a"):
                values[f"{prefix}_{venue}{stat}_r5"] = np.full(count, np.nan)
        for venue in ("h", "a"):
            if "s" in stats and "st" in stats:
                values[f"{prefix}_{venue}s_ratio_r5"] = np.full(count, np.nan)
    dates = events.Date.to_numpy("datetime64[ns]")
    numbers = events[stats].to_numpy(float)
    row_ids = events.row.to_numpy()
    home = events.side.eq("home").to_numpy()
    for positions in events.groupby("team", sort=False).indices.values():
        team_dates = dates[positions]
        end = np.searchsorted(team_dates, team_dates, side="left")
        start = np.maximum(0, end - 5)
        history = numbers[positions]
        finite = np.isfinite(history)
        total = np.vstack([np.zeros(len(stats)), np.cumsum(np.where(finite, history, 0), axis=0)])
        observed = np.vstack([np.zeros(len(stats)), np.cumsum(finite, axis=0)])
        sums = total[end] - total[start]
        ns = observed[end] - observed[start]
        means = np.divide(sums, ns, out=np.full_like(sums, np.nan), where=ns > 0)
        # Goal form uses the mean of the last five matches, including missing scores.
        means[:, :2] = np.where(ns[:, :2] == (end - start)[:, None], means[:, :2], np.nan)
        rest = np.full(len(positions), np.nan)
        valid = end > 0
        rest[valid] = (team_dates[valid] - team_dates[end[valid] - 1]) / np.timedelta64(1, "D")
        ratios = np.full(len(positions), np.nan)
        if "s" in stats and "st" in stats:
            indices = [stats.index("s"), stats.index("st")]
            pair = history[:, indices]
            pair = np.where(np.isfinite(pair).all(axis=1)[:, None], pair, 0)
            totals = np.vstack([np.zeros(2), np.cumsum(pair, axis=0)])
            prior = totals[end] - totals[start]
            np.divide(prior[:, 1], prior[:, 0], out=ratios, where=prior[:, 0] > 0)
        for prefix, select in [("home", home[positions]), ("away", ~home[positions])]:
            dest = row_ids[positions[select]]
            for i, name in enumerate(stats):
                if name in ("gf", "ga"):
                    values[f"{prefix}_{name}_r5"][dest] = means[select, i]
                else:
                    for venue in ("h", "a"):
                        values[f"{prefix}_{venue}{name}_r5"][dest] = means[select, i]
            values[f"{prefix}_gd_r5"][dest] = means[select, 0] - means[select, 1]
            values[f"{prefix}_days_since_last"][dest] = rest[select]
            if "s" in stats and "st" in stats:
                for venue in ("h", "a"):
                    values[f"{prefix}_{venue}s_ratio_r5"][dest] = ratios[select]
    if "league" in frame:
        rate = np.full(count, np.nan)
        for positions in frame.groupby("league", sort=False).indices.values():
            order = positions[np.argsort(frame.Date.to_numpy()[positions], kind="stable")]
            outcomes = frame.y_ht_draw.to_numpy(float)[order]
            observed = np.isfinite(outcomes)
            dates = frame.Date.to_numpy("datetime64[ns]")[order]
            stop = np.searchsorted(dates, dates - np.timedelta64(30, "D"), side="left")
            ns = np.r_[0, np.cumsum(observed)][stop]
            sums = np.r_[0, np.cumsum(np.where(observed, outcomes, 0))][stop]
            rate[order] = np.divide(sums, ns, out=np.full(len(order), np.nan), where=ns >= 50)
        values["league_ht_draw_rate_historical"] = rate
    return values


def _fails_for(*datasets):
    """Mark only the specified files when the test classes are built."""
    def decorate(method):
        method.failures = datasets
        return method
    return decorate


class _StoredRules:
    def setUp(self):
        if not (ROOT / self.relative).is_file():
            self.skipTest(f"Unavailable local history: {self.relative}")
        self.frame = _dataset(self.relative)

    def finish(self, detail, failures):
        detail.update(dataset=self.relative, rows=len(self.frame), failures=failures)
        if os.environ.get("TRUTH_COUNTS") == "1":
            print("TRUTH_COUNTS " + self._testMethodName + " " + json.dumps(detail, default=str, sort_keys=True))
        self.assertFalse(failures, json.dumps(detail, default=str, sort_keys=True))

    # One B365H mismatch in all three files. Bundled and Local also lack 9585 PSCH values.
    @_fails_for('Audit', 'Bundled', 'Local')
    def test_stored_matches_agree_with_available_raw_files(self):
        raw, omitted = _raw_matches()
        keys = (["league"] if "league" in self.frame else []) + KEY
        # Several raw snapshots can describe one match. Require one matching
        # source value, and report source conflicts independently of match keys.
        groups = raw.groupby(keys, sort=False)
        source = groups.first().reset_index()
        conflicts = groups[SCORES + _prices(raw)].nunique().gt(1).any(axis=1)
        self.assertFalse(conflicts.any(), f"Conflicting snapshots for {conflicts.sum()} keys")
        joined = self.frame.merge(source, on=keys, suffixes=("_stored", "_raw"), how="left", indicator=True)
        matched = joined._merge.eq("both")
        self.assertTrue(matched.any(), "No match keys from the available raw data")
        columns = [column for column in SCORES + _prices(self.frame)
                   if column + "_stored" in joined and column + "_raw" in joined]
        mismatches, comparisons = {}, {}
        for column in columns:
            actual = joined[column + "_stored"].to_numpy(float)
            expected = joined[column + "_raw"].to_numpy(float)
            mask = matched.to_numpy() & np.isfinite(expected)
            comparisons[column] = int(mask.sum())
            bad = mask & ~np.isclose(actual, expected, atol=1e-10, rtol=1e-10, equal_nan=True)
            if bad.any():
                mismatches[column] = int(bad.sum())
        uncovered = joined.loc[~matched]
        gaps = uncovered.groupby([c for c in ("league", "season") if c in uncovered]).size().to_dict() if "league" in uncovered else {"no stored league": len(uncovered)}
        detail = {"raw_completed_records": len(raw), "raw_files": int(raw.source.nunique()),
                  "matched_rows": int(matched.sum()), "uncovered_rows": int((~matched).sum()),
                  "uncovered_league_seasons": {str(k): int(v) for k, v in gaps.items()},
                  "comparison_counts": comparisons, "mismatch_counts": mismatches,
                  "raw_schema_gaps": omitted, "stored_league_available": "league" in self.frame}
        self.finish(detail, [f"{column}: {number} source differences" for column, number in mismatches.items()])

    # Legacy repeats 358 rows by date and teams. It lacks a league column.
    @_fails_for('Legacy',)
    def test_match_keys_are_unique(self):
        keys = (["league"] if "league" in self.frame else []) + KEY
        duplicate = self.frame.duplicated(keys, keep=False)
        cross = self.frame.duplicated(KEY, keep=False)
        cross_leagues = 0
        if "league" in self.frame and cross.any():
            cross_leagues = int(self.frame.loc[cross].groupby(KEY).league.nunique().gt(1).sum())
        self.finish({"keys": keys, "duplicate_rows": int(duplicate.sum()),
                     "extra_rows": int(self.frame.duplicated(keys).sum()),
                     "cross_league_date_team_groups": cross_leagues, "examples": _sample(self.frame, duplicate)},
                    [f"{int(duplicate.sum())} rows repeat a match key"] if duplicate.any() else [])

    # In each file, 461 pairs repeat the same teams, date, scores and B365 odds.
    @_fails_for("Audit", "Bundled", "Local")
    def test_matches_do_not_repeat_across_leagues(self):
        if "league" not in self.frame:
            self.skipTest(f"No league column in {self.relative}")
        repeated = self.frame.loc[self.frame.duplicated(KEY, keep=False)]
        groups = repeated.groupby(KEY).league.nunique()
        cross = groups.gt(1)
        identical = repeated.duplicated(KEY + SCORES + ["B365H", "B365D", "B365A"])
        self.finish({"cross_league_groups": int(cross.sum()), "same_scores_and_prices": int(identical.sum())},
                    [f"{int(cross.sum())} date and team keys occur in different leagues"] if cross.any() else [])

    def test_match_dates_do_not_exceed_raw_results(self):
        raw, _ = _raw_matches()
        maximum = raw.Date.max()
        failures = []
        global_bad = self.frame.Date.isna() | self.frame.Date.gt(maximum)
        if global_bad.any():
            failures.append(f"{int(global_bad.sum())} missing or later-than-raw dates")
        counts, gaps = {}, []
        if "league" in self.frame:
            for league, group in self.frame.groupby("league"):
                source = raw.loc[raw.league.eq(league)]
                if source.empty:
                    gaps.append(league)
                    continue
                bad = group.Date.gt(source.Date.max())
                counts[league] = {"rows": len(group), "raw_latest": source.Date.max(), "later_rows": int(bad.sum())}
                if bad.any():
                    failures.append(f"{league}: {int(bad.sum())} dates exceed league raw results")
        else:
            gaps.append("stored league absent; per-league date comparison unavailable")
        self.finish({"raw_latest": maximum, "dataset_latest": self.frame.Date.max(),
                     "global_bad_dates": int(global_bad.sum()), "league_counts": counts,
                     "unavailable_league_sources": gaps}, failures)

    # Both files have one invalid api_home_mean and two invalid api_away_mean values.
    @_fails_for('Bundled', 'Local')
    def test_recorded_odds_are_valid(self):
        columns = _prices(self.frame)
        if not columns:
            self.skipTest(f"No recorded decimal price columns in {self.relative}; only transformed odds remain")
        missing, invalid = {}, {}
        for column in columns:
            values = self.frame[column].to_numpy(float)
            missing[column] = int(np.isnan(values).sum())
            bad = ~np.isnan(values) & (~np.isfinite(values) | (values <= 1))
            if bad.any():
                invalid[column] = int(bad.sum())
        prices, source = _triplet(self.frame)
        complete = np.isfinite(prices).all(axis=1) & (prices > 1).all(axis=1)
        self.finish({"price_columns": columns, "missing_prices": missing, "invalid_prices": invalid,
                     "market_triplet": source, "complete_market_rows": int(complete.sum()),
                     "incomplete_market_rows": int((~complete).sum())},
                    [f"{column}: {number} invalid prices" for column, number in invalid.items()])

    def test_stored_market_probabilities_sum_to_one(self):
        prices, source = _triplet(self.frame)
        eligible = np.isfinite(prices).all(axis=1) & (prices > 1).all(axis=1)
        if not eligible.any():
            self.skipTest(f"No complete valid market triplets in {self.relative}")
        reciprocal = 1 / prices[eligible]
        probabilities = reciprocal / reciprocal.sum(axis=1, keepdims=True)
        triplets = pd.DataFrame(prices[eligible], columns=["B365H", "B365D", "B365A"])
        draw = steps.normalized_draw_prob(triplets)
        np.testing.assert_allclose(draw, probabilities[:, 1], rtol=0, atol=1e-12)
        bad = ~np.isclose(probabilities[:, 0] + draw + probabilities[:, 2], 1, rtol=0, atol=1e-12)
        self.finish({"triplet_source": source, "eligible_rows": int(eligible.sum()),
                     "excluded_rows": int((~eligible).sum()), "bad_sums": int(bad.sum())},
                    [f"{int(bad.sum())} normalized triplets do not sum to 1"] if bad.any() else [])

    # Legacy has one label without a complete half-time score.
    @_fails_for('Legacy',)
    def test_stored_targets_match_half_time_scores(self):
        complete = self.frame[["HTHG", "HTAG"]].notna().all(axis=1)
        observed = self.frame.y_ht_draw.notna()
        proxy = self.frame.get("ft_only", pd.Series(False, index=self.frame.index)).fillna(False).eq(True)
        expected = self.frame.HTHG.eq(self.frame.HTAG).astype(int)
        wrong = complete & observed & self.frame.y_ht_draw.ne(expected)
        unobserved = (complete & ~proxy) & ~observed
        invented = (~complete | proxy) & observed
        counts = {"complete_score_rows": int(complete.sum()), "observed_labels": int(observed.sum()),
                  "full_time_only_rows": int(proxy.sum()), "wrong_labels": int(wrong.sum()),
                  "missing_observed_labels": int(unobserved.sum()), "labels_without_actual_half_time_scores": int(invented.sum())}
        self.finish(counts, [f"{name}: {value}" for name, value in counts.items()
                             if name in ("wrong_labels", "missing_observed_labels", "labels_without_actual_half_time_scores") and value])

    # Both files differ in 229 home_gf_r5 and 233 league rate values, among others.
    @_fails_for('Bundled', 'Local')
    def test_stored_features_match_prior_history(self):
        expected = _prior_features(self.relative)
        eligible = ~self.frame.get("ft_only", pd.Series(False, index=self.frame.index)).fillna(False).eq(True).to_numpy()
        mismatch, checked, samples = {}, {}, {}
        for column, values in expected.items():
            if column not in self.frame:
                continue
            actual = self.frame[column].to_numpy(float)
            bad = eligible & ~np.isclose(actual, values, rtol=1e-8, atol=1e-8, equal_nan=True)
            checked[column] = {"rows": int(eligible.sum()), "stored_nonmissing": int(np.isfinite(actual[eligible]).sum()),
                               "recomputed_nonmissing": int(np.isfinite(values[eligible]).sum())}
            if bad.any():
                mismatch[column] = int(bad.sum())
                index = np.flatnonzero(bad)[0]
                samples[column] = {"row": int(index), "stored": actual[index], "expected": values[index]}
        self.assertTrue(checked, "No stored history features to compare")
        self.finish({"checked_columns": checked, "mismatch_counts": mismatch, "first_differences": samples,
                     "excluded_full_time_only_rows": int((~eligible).sum()),
                     "order": "Date ascending; stored row order for prior ties; current date excluded; last five matches at both venues",
                     "league_cutoff": "strictly before match date minus 30 days; at least 50 observed labels",
                     "unavailable_features": "expected goals and fitted submodel states are outside this stored-feature rule"},
                    [f"{column}: {number} prior-history differences" for column, number in mismatch.items()])


def _stored_case(name, relative):
    # Wrap the method so expectedFailure cannot affect another dataset.
    def expected(method):
        @unittest.expectedFailure
        @wraps(method)
        def check(self):
            method(self)
        return check

    attrs = {"relative": relative}
    for key, method in vars(_StoredRules).items():
        if name in getattr(method, "failures", ()):
            attrs[key] = expected(method)
    return type(f"TestStored{name}", (_StoredRules, unittest.TestCase), attrs)


for _name, _relative in DATASETS.items():
    globals()[f"TestStored{_name}"] = _stored_case(_name, _relative)


def _require_files(*paths):
    missing = [str(path) for path in paths if not (ROOT / path).is_file()]
    if missing:
        raise unittest.SkipTest("Missing local input: " + ", ".join(missing))


def _read_json(path):
    _require_files(path)
    return json.loads((ROOT / path).read_text())


def _evidence(**values):
    if os.environ.get("TRUTH_COUNTS") == "1":
        print(json.dumps(values, default=str, sort_keys=True))


class ReportedMetadata(unittest.TestCase):
    def setUp(self):
        self.summary = _read_json("models/v4/v4_metrics.json")["training_summary"]

    # The metrics report 2018-08-19 on both sides.
    @unittest.expectedFailure
    def test_reported_train_validation_dates_are_disjoint(self):
        self.assertLess(self.summary["train_period"].split()[-1], self.summary["val_period"].split()[0])

    # The metrics report 2022-04-30 on both sides.
    @unittest.expectedFailure
    def test_reported_validation_test_dates_are_disjoint(self):
        self.assertLess(self.summary["val_period"].split()[-1], self.summary["test_period"].split()[0])

    # The named V3 file is absent. The manifest names V2 and dataset_path selects current.
    @unittest.expectedFailure
    def test_reported_dataset_is_available_and_identifiable(self):
        from src.history import dataset_path

        named = self.summary["dataset"]
        manifest = _read_json("models/v4/v4_paths.json")["mega_dataset"]
        selected = str(dataset_path())
        _evidence(named=named, available=(ROOT / named).is_file(), manifest=manifest, selected=selected)
        self.assertTrue((ROOT / named).is_file(), f"Missing {named}, manifest {manifest}, selected {selected}")
        self.assertEqual((manifest, selected), (named, named))


class ReferenceReplay(unittest.TestCase):
    """Replay saved artifacts. Never fit a model or persist the reconstructed history."""

    @classmethod
    def setUpClass(cls):
        from src import merge_understat_xg
        from src.predict_v4 import V4Predictor

        cls.report = _read_json("models/v4/v4_metrics.json")
        cls.summary = cls.report["training_summary"]
        paths = _read_json("models/v4/v4_paths.json")
        _require_files(*(path for key, path in paths.items() if key != "model_b_best"),
                       DATASETS["Bundled"], "data/xg/understat_all_xg.csv")
        # Capture the real merger's output in memory, including its date tolerance.
        with redirect_stdout(io.StringIO()), patch.object(pd.DataFrame, "to_parquet", autospec=True) as save:
            merge_understat_xg.main()
            save.assert_called_once()
            history = save.call_args.args[0]
        # An explicit path prevents substitution of the refreshed team models.
        with patch.object(pd, "read_parquet", return_value=history):
            p = V4Predictor.load(mega_path=DATASETS["Bundled"])
        cutoff = pd.Timestamp(cls.summary["test_period"].split()[-1])
        rows = steps.clean_training_rows(history, cutoff)
        with redirect_stdout(io.StringIO()):
            steps.engineer_market_features(rows)
        train, val, test = steps.split_rows(rows)
        def selected(frame):
            return steps.assemble_model_b_features(frame, steps.select_model_b_features(frame))

        with redirect_stdout(io.StringIO()):
            cls.market_features = steps.select_market_features(train, steps.MODEL_A_FEATURES)
            cls.full_features = selected(rows)
            cls.before_test_features = selected(rows.iloc[:len(train) + len(val)])
            cls.training_features = selected(train)
        cls.predictor = p
        cls.n_total = len(rows)
        cls.rate = rows.y_ht_draw.mean()
        cls.reference_train = train
        cls.reference_validation = val
        cls.train_y = train.y_ht_draw.to_numpy(float)
        cls.test_y = test.y_ht_draw.to_numpy(float)
        cls.partitions = {}
        for label, frame in [("train", train), ("val", val), ("test", test)]:
            start, end = frame.Date.min(), frame.Date.max()
            cls.partitions[label] = dict(n=len(frame), period=f"{start.date()} → {end.date()}",
                                         repeats=int(frame.duplicated(KEY).sum()),
                                         proxies=int(frame.league.isin(["USA_MLS", "MEX_LigaMX"]).sum()),
                                         first_day=int(frame.Date.eq(start).sum()),
                                         last_day=int(frame.Date.eq(end).sum()), rate=frame.y_ht_draw.mean())
        cls.test_rows = steps.add_model_b_extra(test, p.dc, p.elo, p.ref_model)
        cls.a = p.scaler_a.transform(steps.build_X(cls.test_rows, p.feat_a, p.medians_a))
        cls.b = steps.build_X(cls.test_rows, p.feat_b, p.medians_b)

    def test_reported_partitions_can_be_reconstructed(self):
        p = self.predictor
        _evidence(total=self.n_total, rate=self.rate, partitions=self.partitions,
                  history_rows=len(p.mega_df), with_xg=int(p.mega_df.xg_home.notna().sum()),
                  a_features=len(p.feat_a), b_features=len(p.feat_b))
        self.assertEqual(self.n_total, self.summary["n_total"])
        self.assertEqual(self.rate, self.summary["draw_rate"])
        for label, details in self.partitions.items():
            self.assertEqual(details["n"], self.summary["n_" + label])
            self.assertEqual(details["period"], self.summary[label + "_period"])
        self.assertEqual(p.feat_a, self.report["model_a"]["features"])
        self.assertEqual(p.feat_b, self.report["model_b"]["features"])
        self.assertEqual(p.best_b, self.report["model_b"]["best_model"])
        self.assertFalse(self.test_rows.duplicated(["league"] + KEY).any())
        self.assertTrue(self.test_rows[["HTHG", "HTAG"]].notna().all().all())
        np.testing.assert_array_equal(self.test_y, self.test_rows.HTHG.eq(self.test_rows.HTAG))
        for name in p.feat_a + p.feat_b:
            self.assertIn(name, self.test_rows)
            self.assertTrue(self.test_rows[name].notna().any(), name)
        self.assertTrue(np.isfinite(self.a).all() and np.isfinite(self.b).all())

    def test_reference_feature_lists_match_current_selection(self):
        self.assertEqual(self.market_features, self.predictor.feat_a)
        self.assertEqual(self.full_features, self.predictor.feat_b)
        self.assertFalse(set(self.full_features) & (API_PRICES | set(SCORES) | {"n_bookmakers", steps.TARGET}))

    def test_reference_feature_selection_is_unchanged_without_test_rows(self):
        changed = sorted(set(self.full_features) ^ set(self.before_test_features))
        _evidence(test_effect=changed, count=len(changed))
        self.assertEqual(self.before_test_features, self.full_features)

    # The full selection included 28 rolling statistics absent from training-only selection.
    @unittest.expectedFailure
    def test_reference_feature_selection_uses_training_only(self):
        changed = sorted(set(self.full_features) ^ set(self.training_features))
        _evidence(held_out_effect=changed, count=len(changed))
        self.assertEqual(self.training_features, self.full_features)

    def prediction_inputs(self, p):
        matches = self.test_rows
        positions = np.flatnonzero((matches.Date == "2024-08-18") & (matches.league == "E0")
                                   & (matches.HomeTeam == "Chelsea") & (matches.AwayTeam == "Man City"))
        self.assertEqual(len(positions), 1)
        pos = positions[0]
        row = matches.iloc[pos]
        with patch.object(p.lr_a, "predict_proba", wraps=p.lr_a.predict_proba) as lr, \
             patch.object(p.xgb_b, "predict", wraps=p.xgb_b.predict) as xgb:
            p.predict(row.HomeTeam, row.AwayTeam, row.B365H, row.B365D, row.B365A, row.league,
                      row.Referee if pd.notna(row.Referee) else None, row.Date)
        matrix = xgb.call_args.args[0]
        self.assertEqual(matrix.feature_names, p.feat_b)
        return pos, lr.call_args.args[0][0], matrix.get_data().toarray()[0]

    def compare_features(self, names, training, prediction):
        mismatch = {name: [float(a), float(b)] for name, a, b in zip(names, training, prediction, strict=True)
                    if not np.isclose(a, b, atol=1e-7, rtol=1e-6)}
        _evidence(match="Chelsea v Man City, E0, 2024-08-18", compared=len(names), differences=mismatch)
        self.assertFalse(mismatch, f"Training and prediction inputs differ: {mismatch}")

    # All three scaled log_ps inputs and odds_spread_draw differed on 2024-08-18.
    @unittest.expectedFailure
    def test_model_a_prediction_matches_training_features(self):
        pos, a, _ = self.prediction_inputs(self.predictor)
        self.compare_features(self.predictor.feat_a, self.a[pos], a)

    def test_model_b_prediction_matches_training_features(self):
        pos, _, b = self.prediction_inputs(self.predictor)
        self.compare_features(self.predictor.feat_b, self.b[pos], b)

    # With V2, all eight expected-goals inputs differed from the reference.
    @unittest.expectedFailure
    def test_model_b_bundled_history_matches_training_features(self):
        from src.predict_v4 import V4Predictor

        predictor = V4Predictor.load(mega_path=DATASETS["Bundled"])
        pos, _, b = self.prediction_inputs(predictor)
        self.compare_features(predictor.feat_b, self.b[pos], b)

    # The local refresh also changed dc_draw_prob and elo_draw_prob (ten differences).
    @unittest.expectedFailure
    def test_model_b_default_history_matches_training_features(self):
        from src.predict_v4 import V4Predictor

        _require_files(DATASETS["Local"])
        predictor = V4Predictor.load()
        pos, _, b = self.prediction_inputs(predictor)
        self.compare_features(predictor.feat_b, self.b[pos], b)

    def test_reported_auc_and_brier_can_be_reproduced(self):
        p = self.predictor
        y = self.test_y
        _, valid, auc, brier = steps.market_scores(self.test_rows, y)
        self.assertTrue(valid.all())
        self.assertEqual(valid.sum(), self.report["market_baseline"]["n_valid"])
        a = np.clip(p.iso_a.predict(p.lr_a.predict_proba(self.a)[:, 1]), .01, .99)
        raw = p.xgb_b.predict(steps.xgb.DMatrix(self.b, feature_names=p.feat_b))
        b = np.clip(p.iso_b.predict(raw), .01, .99)
        scores = {"market_baseline": (auc, brier), "model_a": steps.scores(y, a), "model_b": steps.scores(y, b)}
        edge = steps.edge(a, b).mean()
        _evidence(scores=scores, valid=int(valid.sum()), mean_edge=edge)
        for name, pair in scores.items():
            suffix = "" if name == "market_baseline" else "_calibrated"
            expected = [self.report[name]["test_" + metric + suffix] for metric in ("auc", "brier")]
            np.testing.assert_allclose(pair, expected, rtol=0, atol=1e-12, err_msg=name)
        self.assertAlmostEqual(edge, self.report["inverted_edge"]["mean"], places=12)

    def test_constant_comparison_uses_identical_test_matches(self):
        y = self.test_y
        prices, _ = _triplet(self.test_rows)
        self.assertTrue(np.isfinite(prices).all() and (prices > 1).all())
        train_rate = self.train_y.mean()
        constant = steps.constant_forecast(self.train_y, y)
        auc, brier = steps.scores(y, constant)
        reference = {model: self.report[model]["test_brier_calibrated"] for model in ("model_a", "model_b")}
        _evidence(train_rate=train_rate, test_rate=y.mean(), auc=auc, train_constant_test_brier=brier,
                  full_constant_full_brier=self.rate * (1 - self.rate),
                  full_constant_test_brier=np.mean((y - self.rate)**2),
                  brier_reduction={name: brier - score for name, score in reference.items()})
        self.assertEqual(auc, .5)
        self.assertAlmostEqual(brier, y.mean() * (1 - train_rate)**2 + (1 - y.mean()) * train_rate**2)
        for score in reference.values():
            self.assertLess(score, brier)
        self.assertLess(brier, self.report["market_baseline"]["test_brier"])

    def test_evaluation_replays_reference_matches_and_scores(self):
        from src import evaluate as ev

        models = ["Model A", "Model B"]
        tables = ev.reference_tables(self.reference_train, self.reference_validation,
                                     self.test_rows, self.predictor)
        data = ev.prepare(*tables, models)
        frame, fallback = ev.forecasts(data)
        expected = [f"{row.Date.date()}|{row.league}|{row.HomeTeam}|{row.AwayTeam}"
                    for row in self.test_rows.itertuples()]
        self.assertEqual(frame.match.tolist(), expected)
        np.testing.assert_array_equal(frame.result, self.test_y)
        self.assertEqual(fallback, 0)
        self.assertEqual(len(frame), self.summary["n_test"])
        self.assertEqual(data.overlaps, {"train/validation": "2018-08-19", "validation/test": "2022-04-30"})
        self.assertEqual(ev.seasons(frame).value_counts().to_dict(),
                         {"2122": 551, "2223": 7798, "2324": 7797, "2425": 7678, "2526": 5250})
        np.testing.assert_allclose(frame.market, steps.normalized_draw_prob(self.test_rows))
        scores = ev.bootstrap(frame, [*ev.BASELINES, *models], 5, np.random.default_rng(42))
        for name in scores:
            self.assertEqual(scores[name]["count"][0].sum(), len(expected))
        for model, key in zip(models, ["model_a", "model_b"]):
            reference = self.report[key]
            self.assertAlmostEqual(scores[model]["AUC"][0], reference["test_auc_calibrated"], places=12)
            # The evaluator accumulates in float64, while V4 used float32 for Model B.
            self.assertAlmostEqual(scores[model]["Brier"][0], reference["test_brier_calibrated"], delta=1e-7)


class HistoricalQuoteTests(unittest.TestCase):
    def test_local_half_time_odds_coverage_reconciles(self):
        from src.quote_matches import FIXTURE_COLUMNS, MAX_QUOTE_AGE, QUOTE_FOLDER, load_quotes

        source = QUOTE_FOLDER / "ht_draw_odds.csv"
        _require_files(DATASETS["Bundled"], source, QUOTE_FOLDER / "historical_h2h_odds.json")
        fixtures = pd.read_parquet(ROOT / DATASETS["Bundled"], columns=FIXTURE_COLUMNS)
        accepted, rejected = load_quotes(fixtures)
        n = len(pd.read_csv(source, usecols=["event_id"]))
        positions = pd.concat([accepted.source_row, rejected.source_row])
        self.assertEqual(sorted(positions), list(range(n)))
        self.assertTrue(rejected.reason.str.len().gt(0).all())
        self.assertFalse(accepted.empty)
        self.assertTrue(accepted.event_id.is_unique)
        self.assertFalse(accepted.duplicated(FIXTURE_COLUMNS).any())
        age = accepted.commence_time - accepted.snapshot_ts
        self.assertTrue((age.gt(pd.Timedelta(0)) & age.le(MAX_QUOTE_AGE)).all())
        prices = accepted[["ht_draw_pinnacle", "ft_home", "ft_draw", "ft_away"]]
        self.assertTrue((np.isfinite(prices) & prices.gt(1)).all().all())
        _evidence(total=n, accepted=len(accepted), rejected=rejected.reason.value_counts().to_dict(),
                  leagues=accepted.league.value_counts().to_dict())


class InstalledForecasts(unittest.TestCase):
    def test_full_panel(self):
        import install
        from src import experiments, full_panel, prematch
        manifest = json.loads((ROOT / install.MANIFEST).read_text())
        for path in manifest:
            if not (ROOT / path).is_file():
                self.skipTest(f"Full panel needs {path}")
        files = {name for name, _ in install.payload(ROOT)}
        self.assertFalse(any(name.startswith(("data/bets", "models/experiments", "data/processed/daily_trial",
                                              "data/processed/current")) for name in files))
        with patch.object(experiments, "frozen_models", side_effect=AssertionError("private experiment")), \
                patch.object(experiments, "select", side_effect=AssertionError("new selection")), \
                patch("src.agent_trial.record", side_effect=AssertionError("paper record")):
            example = full_panel.demo()
        self.assertEqual(example["recommendation"], "NO BET")
        values = example["models"]["probabilities"]
        self.assertEqual(set(values), full_panel.REQUIRED)
        self.assertAlmostEqual(values["A"], prematch.candidate_a([2.2, 3.4, 3.6]))
        self.assertAlmostEqual(values["market"], (1/2.05) / (1/3.1 + 1/2.05 + 1/4.2))
        self.assertAlmostEqual(example["research_blend"], .4016387342213509 * values["market"]
                               + .05415257230335276 * values["calibrated"]
                               + .15445387024483576 * values["A"] + .38975482323046046 * values["B"])
        stats = dict(fixture=example["fixture"], source="https://example.org/sheet",
                     published_at="2026-12-17T13:50Z", observed_at="2026-12-17T13:55Z",
                     through="2026-12-16T21:00Z")
        for side in ("home", "away"):
            stats[side] = [dict(player_id=side+str(i), starts=10, shots=3, xg=.35, against=4)
                           for i in range(11)]
        result = dict(fixture=example["fixture"], kickoff="2026-12-17T15:00Z",
                      as_of="2026-12-17T14:00Z", ht_draw=.45)
        player = full_panel.player_forecast(stats, result)
        self.assertLess(abs(player["simulated"] - player["exact"]), .015)
        self.assertEqual(player["player_weight"], 0)
        for change in [dict(through="2026-12-17T10:00Z"), dict(observed_at="2026-12-17T15:05Z"),
                       dict(home=stats["away"]), dict(home=stats["home"][:-1])]:
            with self.assertRaises(ValueError):
                full_panel.player_forecast(dict(stats, **change), result)
