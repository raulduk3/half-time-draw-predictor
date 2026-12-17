"""Offline paired evaluation of half-time draw probabilities.

Run from the project root with python -m src.evaluate --help.
Input CSV columns: split, match, date, league, result, season (optional), market,
and a column for each named model. Use train, validation and test for split.
Use 1 for a half-time draw and 0 otherwise. Supply normalized full-time draw
probabilities on validation and test rows, and model probabilities on test rows.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import shlex
import sys
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


BASELINES = ("Constant", "League", "Market")
KEYS = ("match", "date", "league", "result")


def _validate(frame, probabilities):
    required = {*KEYS, *probabilities}
    if frame.empty or not frame.columns.is_unique or not required.issubset(frame):
        raise ValueError(f"Expected a nonempty table with unique columns {sorted(required)}")
    data = frame.copy().reset_index(drop=True)
    for key in ("match", "league"):
        text = data[key].astype("string").str.strip()
        if text.isna().any() or text.eq("").any():
            raise ValueError(f"Missing {key}")
        data[key] = text
    if data.match.duplicated().any():
        raise ValueError("Duplicate match identifier")
    if pd.api.types.is_numeric_dtype(data.date):
        raise ValueError("Supply calendar dates instead of numeric timestamps")
    data["date"] = pd.to_datetime(data.date, errors="coerce").dt.normalize()
    if data.date.isna().any() or not data.result.isin([0, 1]).all():
        raise ValueError("Dates must be valid and results must be binary")
    data["result"] = data.result.astype(int)
    for name in probabilities:
        p = pd.to_numeric(data[name], errors="coerce")
        if p.isna().any() or not p.between(0, 1).all():
            raise ValueError(f"Missing or invalid probability in {name}")
        data[name] = p.astype(float)
    return data


def prepare(train, validation, test, models):
    """Validate the three partitions before any forecast can use their rows."""
    reserved = {*KEYS, *BASELINES, "season", "market", "split"}
    if (not models or isinstance(models, str) or len(set(models)) != len(models)
            or reserved.intersection(models) or any(not name.strip() for name in models)):
        raise ValueError("Supply unique model names distinct from the input fields and baselines")
    train = _validate(train, [])
    validation = _validate(validation, ["market"])
    test = _validate(test, ["market", *models])
    if pd.concat([train.match, validation.match, test.match]).duplicated().any():
        raise ValueError("Match identifiers overlap across partitions")
    overlaps = {}
    for name, left, right in [("train/validation", train, validation),
                              ("validation/test", validation, test)]:
        end = left.date.max()
        if end > right.date.min():
            raise ValueError(f"Out-of-order dates at {name}")
        if end == right.date.min():
            overlaps[name] = end.date().isoformat()
    return Partitions(train, validation, test, overlaps)


@dataclass
class Partitions:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    overlaps: dict[str, str]

    @property
    def constant(self):
        return self.train.result.mean()

    def league_rates(self):
        rates = self.test.league.map(self.train.groupby("league").result.mean())
        return rates.fillna(self.constant), int(rates.isna().sum())


def market_probability(frame):
    prices = frame[["B365H", "B365D", "B365A"]].to_numpy(float)
    if not np.isfinite(prices).all() or (prices <= 1).any():
        raise ValueError("Require complete decimal prices above 1")
    implied = 1 / prices
    return implied[:, 1] / implied.sum(axis=1)


def fit_market(validation):
    return IsotonicRegression(out_of_bounds="clip").fit(validation.market, validation.result)


def forecasts(data):
    """Freeze every forecast before the first bootstrap draw."""
    test = data.test.copy()
    test["Constant"] = data.constant
    test["League"], fallback = data.league_rates()
    curve = fit_market(data.validation)
    test["Market"] = np.clip(curve.predict(test.market), .01, .99)
    return test, fallback


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float),
                     where=denominator != 0)


def auc(negative, positive):
    """Rows are samples. Columns count outcomes at distinct ascending probabilities."""
    below = np.cumsum(negative, axis=1) - negative
    wins = (positive * (below + .5 * negative)).sum(axis=1)
    return _ratio(wins, negative.sum(axis=1) * positive.sum(axis=1))


def brier(p, negative, positive):
    errors = negative * p**2 + positive * (1 - p)**2
    return errors.sum(axis=1) / (negative + positive).sum(axis=1)


def log_loss(p, negative, positive):
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    losses = -negative * np.log1p(-clipped) - positive * np.log(clipped)
    return losses.sum(axis=1) / (negative + positive).sum(axis=1)


def calibration(p, negative, positive):
    # Each distinct probability is present once in p, which is sorted.
    edges = np.searchsorted(p, np.arange(1, 10) / 10)
    counts = positive + negative

    def by_bin(values):
        sums = np.cumsum(values, axis=1)
        prefix = np.column_stack((np.zeros(len(values)), sums))
        return np.diff(prefix[:, np.r_[0, edges, len(p)]], axis=1)

    n = by_bin(counts)
    return n, _ratio(by_bin(counts * p), n), _ratio(by_bin(positive), n)


def seasons(test):
    start = test.date.dt.year - (test.date.dt.month < 7).astype(int)
    inferred = start.map(lambda year: f"{year % 100:02d}{(year + 1) % 100:02d}")
    if "season" not in test:
        return inferred
    supplied = test.season.astype("string").str.strip()
    return supplied.mask(supplied.isna() | supplied.eq(""), inferred)


METRICS = ("AUC", "Brier", "Log loss")


def score_samples(frame, names, batches):
    """Count sampled outcomes per distinct forecast. Reuse the same row indices for every model."""
    y = frame.result.to_numpy(int)
    ranks = {}
    for name in names:
        p, rank = np.unique(frame[name].to_numpy(float), return_inverse=True)
        ranks[name] = p, 2 * rank + y

    results = {name: [] for name in names}
    for indices in batches:
        for name, (p, codes) in ranks.items():
            # Offsets keep each replicate in a separate section of the histogram.
            width = 2 * len(p)
            sampled = codes[indices] + width * np.arange(len(indices))[:, None]
            counts = np.bincount(sampled.ravel(), minlength=width * len(indices))
            counts = counts.reshape(len(indices), len(p), 2)
            negative, positive = counts[:, :, 0], counts[:, :, 1]
            n, mean, observed = calibration(p, negative, positive)
            results[name].append({
                "AUC": auc(negative, positive),
                "Brier": brier(p, negative, positive),
                "Log loss": log_loss(p, negative, positive),
                "count": n, "predicted": mean, "observed": observed,
            })
    return {name: {key: np.concatenate([batch[key] for batch in batches])
                   for key in batches[0]} for name, batches in results.items()}


def groups(test, overlaps):
    yield "Full period", test
    if "validation/test" in overlaps:
        later = test.loc[test.date > pd.Timestamp(overlaps["validation/test"])]
        if not later.empty:
            yield "After validation", later
    for season, part in test.groupby(seasons(test)):
        yield f"Season {season}", part
    for league, part in test.groupby("league"):
        yield f"League {league}", part


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float
    valid: int


def interval(values):
    """The first value is the original estimate. Only the remaining values are resamples."""
    draws = np.asarray(values[1:], dtype=float)
    valid = draws[np.isfinite(draws)]
    low, high = np.percentile(valid, [2.5, 97.5], method="linear") if valid.size else (np.nan, np.nan)
    return Estimate(values[0], low, high, len(valid))


def _best(values, metric):
    return (np.max if metric == "AUC" else np.min)(values, axis=0)


def best_baselines(scores, metric):
    values = np.array([scores[name][metric][0] for name in BASELINES])
    best = _best(values, metric)
    return [name for name, value in zip(BASELINES, values) if np.isclose(value, best, rtol=0, atol=1e-14)]


def differences(scores, model, metric):
    winners = best_baselines(scores, metric)
    if not winners:
        missing = Estimate(np.nan, np.nan, np.nan, 0)
        return missing, missing
    model_scores = scores[model][metric]
    fixed = scores[winners[0]][metric]
    reselected = _best([scores[name][metric] for name in BASELINES], metric)
    return interval(model_scores - fixed), interval(model_scores - reselected)


def verdict(estimate, metric):
    if not estimate.valid:
        return "unavailable"
    if estimate.low <= 0 <= estimate.high:
        return "no difference shown"
    return "better" if (estimate.low > 0) == (metric == "AUC") else "worse"


def bootstrap(frame, names, repeats, rng):
    if repeats < 1:
        raise ValueError("Require at least one bootstrap replicate")
    n = len(frame)

    def batches():
        yield np.arange(n)[None, :]
        batch_size = max(1, min(256, 1_000_000 // n))
        for start in range(0, repeats, batch_size):
            yield rng.integers(0, n, size=(min(batch_size, repeats - start), n))

    return score_samples(frame, names, batches())


def reference_tables(train, validation, test, predictor):
    """Use the saved V4 feature order and calibrators on reconstructed test rows."""
    from src import v4_steps as steps

    def table(rows):
        keys = rows[["league", "HomeTeam", "AwayTeam"]].astype(str)
        match = rows.Date.dt.strftime("%Y-%m-%d") + "|" + keys.league + "|" + keys.HomeTeam + "|" + keys.AwayTeam
        return pd.DataFrame({"match": match, "date": rows.Date, "league": rows.league,
                             "season": rows.season, "result": rows.y_ht_draw,
                             "market": market_probability(rows)})

    p = predictor
    a = p.scaler_a.transform(steps.build_X(test, p.feat_a, p.medians_a))
    b = steps.build_X(test, p.feat_b, p.medians_b)
    if p.best_b != "XGBoost" or p.xgb_b is None:
        raise ValueError("Expected the saved V4 XGBoost reference")
    raw_b = p.xgb_b.predict(steps.xgb.DMatrix(b, feature_names=p.feat_b))
    scored = table(test)
    scored["Model A"] = np.clip(p.iso_a.predict(p.lr_a.predict_proba(a)[:, 1]), .01, .99)
    scored["Model B"] = np.clip(p.iso_b.predict(raw_b), .01, .99)
    return table(train), table(validation), scored


def load_reference():
    import json
    from contextlib import redirect_stdout

    from src import v4_steps as steps
    from src.history import BUNDLED
    from src.merge_understat_xg import reconstruct_history
    from src.predict_v4 import V4Predictor

    report = json.loads(Path("models/v4/v4_metrics.json").read_text())
    summary = report["training_summary"]
    cutoff = pd.Timestamp(summary["test_period"].split()[-1])
    # Explicit history selects the bundled team models, even after a local refresh.
    p = V4Predictor.load(mega_path=str(BUNDLED))
    if any(model is None for model in (p.dc, p.elo, p.ref_model)):
        raise ValueError("Missing a saved V4 team or referee model")
    with redirect_stdout(sys.stderr):
        rows = steps.clean_training_rows(reconstruct_history(), cutoff)
        train, val, test = steps.split_rows(steps.engineer_market_features(rows))
        for label, part in [("train", train), ("val", val), ("test", test)]:
            period = f"{part.Date.min().date()} → {part.Date.max().date()}"
            if len(part) != summary["n_" + label] or period != summary[label + "_period"]:
                raise ValueError(f"Reference {label} period or size changed")
        test = steps.add_model_b_extra(test, p.dc, p.elo, p.ref_model)
    tables = reference_tables(train, val, test, p)
    scored = tables[-1]
    for model in ["Model A", "Model B"]:
        metrics = report[model.lower().replace(" ", "_")]
        expected = [metrics["test_auc_calibrated"], metrics["test_brier_calibrated"]]
        if not np.allclose(steps.scores(scored.result, scored[model]), expected, atol=1e-7, rtol=0):
            raise ValueError(f"{model} failed the reference replay")
    return tables


class Comparison(NamedTuple):
    metric: str
    model: str
    winners: list[str]
    fixed: Estimate
    reselected: Estimate


@dataclass
class GroupResult:
    name: str
    n: int
    draws: int
    scores: dict[str, dict[str, Estimate]]
    comparisons: list[Comparison]
    calibration: list[tuple[str, int, int, Estimate, Estimate]]

    def conclusions(self):
        return [(winners, verdict(fixed, metric), verdict(reselected, metric))
                for metric, _, winners, fixed, reselected in self.comparisons]


def summarize(name, frame, models, repeats, rng):
    samples = bootstrap(frame, [*BASELINES, *models], repeats, rng)
    scores = {}
    comparisons = []
    bins = []
    for forecast, values in samples.items():
        scores[forecast] = {metric: interval(values[metric]) for metric in METRICS}
        for i, count in enumerate(values["count"][0]):
            predicted = interval(values["predicted"][:, i])
            observed = interval(values["observed"][:, i])
            bins.append((forecast, i, int(count), predicted, observed))
    for metric in METRICS:
        winners = best_baselines(samples, metric)
        for model in models:
            fixed, reselected = differences(samples, model, metric)
            comparisons.append(Comparison(metric, model, winners, fixed, reselected))
    return GroupResult(name, len(frame), int(frame.result.sum()), scores, comparisons, bins)


@dataclass
class Evaluation:
    groups: list[GroupResult]
    sizes: list[int]
    dates: list[tuple[str, str]]
    overlaps: dict[str, str]
    fallback: int
    inferred: int
    constant: float
    repeats: int
    seed: int


def evaluate(train, validation, test, models, *, repeats=2000, seed=42):
    """Evaluate all supplied model columns and all baselines on the same test rows."""
    data = prepare(train, validation, test, models)
    frame, fallback = forecasts(data)
    rng = np.random.default_rng(seed)
    results = [summarize(name, part, models, repeats, rng)
               for name, part in groups(frame, data.overlaps)]
    parts = (data.train, data.validation, frame)
    sizes = [len(part) for part in parts]
    dates = [(part.date.min().date().isoformat(), part.date.max().date().isoformat()) for part in parts]
    inferred = len(frame)
    if "season" in frame:
        inferred = int(frame.season.astype("string").fillna("").str.strip().eq("").sum())
    return Evaluation(results, sizes, dates, data.overlaps, fallback, inferred, data.constant, repeats, seed)


def _number(value):
    if not np.isfinite(value):
        return "unavailable"
    return f"{value:.3g}" if 0 < abs(value) < 1e-6 else f"{value:.6f}"


def _bounds(estimate):
    if not estimate.valid:
        return "unavailable"
    return f"[{_number(estimate.low)}, {_number(estimate.high)}]"


def _table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", "&#124;").replace("\n", " ") for c in cells) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def _group_report(group, repeats):
    yield f"## {group.name}"
    yield f"{group.n:,} matches. {group.draws:,} half-time draws ({group.draws / group.n:.2%})."
    scores = []
    for name, metrics in group.scores.items():
        row = [name]
        for estimate in metrics.values():
            label = f"{_number(estimate.value)} {_bounds(estimate)}"
            if estimate.valid != repeats:
                label += f" ({estimate.valid} valid)"
            row.append(label)
        scores.append(row)
    yield _table(["Forecast", *METRICS], scores)

    rows = []
    for metric, name, winners, fixed, reselected in group.comparisons:
        rows.append([name, metric, ", ".join(winners) or "unavailable", _number(fixed.value),
                     _bounds(fixed), verdict(fixed, metric), _bounds(reselected),
                     verdict(reselected, metric), fixed.valid])
    yield _table(["Model", "Metric", "Best baseline", "Difference", "Fixed 95% interval",
                  "Fixed result", "Reselected 95% interval", "Reselected result", "Valid"], rows)

    rows = []
    for name, i, count, predicted, observed in group.calibration:
        limits = f"[{i/10:.1f}, {(i+1)/10:.1f}" + ("]" if i == 9 else ")")
        rows.append([name, limits, count, _number(predicted.value), _bounds(predicted),
                     _number(observed.value), _bounds(observed), observed.valid])
    bins = _table(["Forecast", "Bin", "Matches", "Mean forecast", "95% interval",
                   "Draw rate", "95% interval", "Valid"], rows)
    yield "<details>\n<summary>Calibration by forecast and probability bin</summary>\n\n" + bins + "\n\n</details>"


def report(result, command, *, reference=False):
    """Format estimates from a single run. Do not select winners from rounded values."""
    full = result.groups[0]
    parts = ["# Half-time draw evaluation", f"Full period results on {full.n:,} matches"]
    strongest = {}
    summary = {}
    for metric, model, winners, fixed, _ in full.comparisons:
        strongest[metric] = ", ".join(winners) or "unavailable"
        summary.setdefault(model, [model]).append(verdict(fixed, metric))
    parts.append(_table(["Full period", *METRICS],
                        [["Best baseline", *strongest.values()], *summary.values()]))
    later = next((group for group in result.groups if group.name == "After validation"), None)
    if later and full.conclusions() == later.conclusions():
        parts.append("The same baselines led after exclusion of the shared test date. "
                     "Both comparison methods kept their original conclusions.")
    if reference:
        parts.append("This replay uses the saved V4 models and the reconstructed training inputs. "
                     "It measures historical probability estimates only. "
                     "The original V3 file is absent. The default predictor uses different inputs. "
                     "See [Stage 1 evidence](TRUTH.md) for the feature and split limitations.")
    parts.extend(["## Method", "Reproduce the tables from the project root.",
                  f"```sh\nsource .venv/bin/activate && {command}\n```"])
    parts.append(_table(["Partition", "First date", "Last date", "Matches"],
                        [[name, *dates, f"{n:,}"] for name, dates, n in
                         zip(("Train", "Validation", "Test"), result.dates, result.sizes)]))
    if result.overlaps:
        shared = ", ".join(f"{name} ({date})" for name, date in result.overlaps.items())
        parts.append(f"The partitions share boundary dates at {shared}. Match identifiers are disjoint.")
    if later:
        removed = full.n - later.n
        parts.append(f"The separate check after validation excludes {removed:,} test matches on the final validation date. "
                     "It keeps all fitted forecasts fixed. It cannot remove earlier overlap or feature leakage.")
    if reference:
        parts.append("The replay merges the bundled V2 history with Understat expected goals in memory. "
                     "It uses the cutoff and positional split from the reference metrics. "
                     "It checks both models against the saved test AUC and Brier scores before the comparison. "
                     "The evaluator uses double precision for all scores. "
                     "The reference fit reused validation data for model selection and calibration.")
    parts.extend([
        f"Constant uses the train draw rate ({result.constant:.6f}). League uses each league’s train rate. "
        f"The global rate replaced unavailable league rates for {result.fallback:,} test matches.",
        "Market uses the normalized full-time draw probability. Isotonic regression fits half-time outcomes on validation matches only. "
        "The forecast limits are 0.01 and 0.99.",
        f"The test table lacks season labels for {result.inferred:,} matches. "
        "These rows use July through June. Season 2122 denotes 2021–22. "
        "Season tables include only the dates within the test period." if reference else
        f"July-to-June seasons replace {result.inferred:,} missing season labels.",
        "Higher AUC is better. Ties receive half credit. Lower Brier score and lower natural-log loss are better. "
        "Only log loss limits probabilities to [1e-15, 1 − 1e-15].",
        f"Brackets give 95% percentile intervals from {result.repeats:,} paired bootstrap samples per group with seed {result.seed}. "
        "Each sample draws matches with replacement at the original group size. All forecasts use the same draws. "
        "The intervals condition on the fitted forecasts. They do not account for time dependence or multiple comparisons.",
        "Each difference equals the model score minus the strongest baseline score for that group and metric. "
        "Fixed intervals use the observed winner. Ties use the first listed winner. Reselected intervals use the best baseline in each sample. "
        "An interval that includes zero gives “no difference shown”. The comparisons use unrounded values.",
        "Valid counts exclude samples with undefined results. AUC requires both outcomes. Empty calibration bins have no mean or rate. "
        "Each bin includes its lower boundary. The final bin includes 1. "
        "The forecast and draw-rate intervals use the same nonempty samples.",
    ])
    parts.append("## Results by group")
    parts.append("The counts below compare each model with the strongest observed baseline in each group. "
                 "Treat these comparisons as exploratory. The intervals have no adjustment for multiple comparisons.")
    counts = []
    for prefix in ("Season", "League"):
        subsets = [group for group in result.groups if group.name.startswith(prefix + " ")]
        for i, (metric, model, *_) in enumerate(full.comparisons):
            labels = [verdict(group.comparisons[i].fixed, metric) for group in subsets]
            counts.append([prefix, len(subsets), model, metric, labels.count("better"),
                           labels.count("no difference shown"), labels.count("worse"), labels.count("unavailable")])
    parts.append(_table(["Group", "Total", "Model", "Metric", "Better", "No difference shown",
                         "Worse", "Unavailable"], counts))
    for group in result.groups:
        parts.extend(_group_report(group, result.repeats))
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference", action="store_true", help="Replay the bundled V4 models")
    source.add_argument("--input", type=Path, help=(
        "Local CSV with split (train, validation, test), match, date, league, result (0/1), "
        "optional season, normalized market probability (market on validation and test), "
        "and model probabilities on test rows"))
    parser.add_argument("--models", nargs="+", help="Test probability columns for --input")
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0:
        parser.error("Provide a positive replicate count and a nonnegative seed")
    if args.reference:
        if args.models:
            parser.error("--reference already specifies Model A and Model B")
        if not __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        tables = load_reference()
        models = ["Model A", "Model B"]
    else:
        if not args.models:
            parser.error("--input requires --models")
        models = args.models
        raw = pd.read_csv(args.input, dtype={"match": str, "league": str, "season": str})
        labels = ("train", "validation", "test")
        if "split" not in raw or set(raw.split) != set(labels):
            parser.error("Require exactly train, validation and test rows in split")
        tables = [raw.loc[raw.split.eq(label)] for label in labels]
    result = evaluate(*tables, models, repeats=args.repeats, seed=args.seed)
    command = shlex.join(["python", "-m", "src.evaluate", *sys.argv[1:]])
    print(report(result, command, reference=args.reference), end="")


if __name__ == "__main__":
    main()
