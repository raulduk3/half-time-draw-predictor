"""Freeze Stage 3 choices on validation matches before the joint replay."""

import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


NAMES = ("A", "B", "C", "D")
ROOT = Path("models/experiments")
KEY = ["Date", "league", "HomeTeam", "AwayTeam"]
PRICES = ["B365H", "B365D", "B365A"]
COLUMNS = KEY + PRICES + ["HTHG", "HTAG", "ft_only", "y_ht_draw"]


def before_test(frame, cutoff):
    return frame.loc[frame.Date < cutoff].copy()


def choose(labels, trials):
    """Prefer the first setting and simplest model on an exact tie."""
    selected = {}
    for name in NAMES:
        scores = []
        for setting, forecast in trials[name]:
            p = np.asarray(forecast, dtype=float)
            if p.shape != labels.shape or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
                raise ValueError(f"Invalid validation probabilities from {name}")
            scores.append({"setting": setting, "brier": float(np.mean((p - labels) ** 2))})
        selected[name] = {**min(scores, key=lambda x: x["brier"]), "trials": scores}
    return selected, min(NAMES, key=lambda name: selected[name]["brier"])


def _model_path(name, root):
    if name not in NAMES:
        raise ValueError("Unrecognized candidate")
    return root / name / "model.pkl"


def save_model(name, model, root=ROOT):
    path = _model_path(name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = pickle.dumps(model, protocol=5)
    with path.open("xb") as output:
        output.write(blob)
    return hashlib.sha256(blob).hexdigest()


def load_model(name, digest, root=ROOT):
    blob = _model_path(name, root).read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Candidate {name} has changed since selection")
    return pickle.loads(blob)


def match_ids(rows):
    return (rows.Date.dt.strftime("%Y-%m-%d") + "|" + rows.league + "|" +
            rows.HomeTeam + "|" + rows.AwayTeam)


def attach_candidates(reference, predictions):
    """Join once by fixture identity, in the original Stage 2 order."""
    if (not reference.match.is_unique or not predictions.match.is_unique
            or set(reference.match) != set(predictions.match)):
        raise ValueError("Reference and candidate fixtures differ")
    result = reference.copy()
    aligned = predictions.set_index("match").loc[result.match]
    for name in NAMES:
        result["Candidate " + name] = aligned[name].to_numpy()
    return result


RUN = ROOT / "stage3"
VALIDATION_START = pd.Timestamp("2018-08-19")
TEST_START = pd.Timestamp("2022-04-30")
TEST_END = pd.Timestamp("2026-02-22")
REPEATS = 2000
SEED = 42


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def clean_fit_periods():
    """Limit the parquet read to pre-test facts. Preserve rejected rows for inspection."""
    from src.clean_matches import clean_matches, strict_periods
    from src.history import BUNDLED

    prior = pd.read_parquet(BUNDLED, columns=COLUMNS, filters=[("Date", "<", TEST_START)])
    train, validation, _ = strict_periods(before_test(prior, TEST_START), VALIDATION_START, TEST_START)
    clean = []
    audit = {}
    for name, frame in (("train", train), ("validation", validation)):
        kept, rejected = clean_matches(frame)
        kept = kept.sort_values("Date", kind="stable").reset_index(drop=True)
        kept.to_parquet(RUN / f"{name}.parquet", index=False)
        rejected.to_csv(RUN / f"{name}_rejected.csv", index=False)
        audit[name] = {"input": len(frame), "accepted": len(kept),
                       "reasons": rejected.reason.value_counts().to_dict(),
                       "first": str(kept.Date.min().date()), "last": str(kept.Date.max().date())}
        clean.append(kept)
    return *clean, audit


def selection_inputs():
    from src.history import BUNDLED
    from src.quote_matches import QUOTE_FOLDER

    paths = [BUNDLED, Path("models/v4/v4_metrics.json"), Path("data/xg/understat_all_xg.csv"),
             QUOTE_FOLDER / "ht_draw_odds.csv", QUOTE_FOLDER / "historical_h2h_odds.json",
             RUN / "train.parquet", RUN / "validation.parquet"]
    paths.extend(Path("src") / f"{name}.py" for name in
                 ("candidates", "clean_matches", "quote_matches", "backtest", "evaluate"))
    return {str(path.relative_to(Path.cwd()) if path.is_absolute() else path): digest(path)
            for path in paths}


def select():
    """Fit and select without access to held-out outcomes."""
    from src.candidates import SETTINGS, features, fit_candidate

    if RUN.exists() or any(_model_path(name, ROOT).exists() for name in NAMES):
        raise FileExistsError("A previous experiment exists. Preserve it and use its frozen results.")
    RUN.mkdir(parents=True)
    train, validation, audit = clean_fit_periods()
    prior = pd.concat([train, validation], ignore_index=True)
    x = features(prior[KEY + PRICES], prior)
    x_train = x.iloc[:len(train)]
    x_val = x.iloc[len(train):].reset_index(drop=True)
    trials = {}
    fitted = {}
    for name in NAMES:
        trials[name] = []
        fitted[name] = []
        for setting in SETTINGS[name]:
            model = fit_candidate(name, x_train, train, setting)
            trials[name].append((setting, model.predict_proba(x_val)))
            fitted[name].append(model)
    selected, primary = choose(validation.y_ht_draw.to_numpy(), trials)
    for name, choice in selected.items():
        idx = SETTINGS[name].index(choice["setting"])
        choice["digest"] = save_model(name, fitted[name][idx])
        restored = load_model(name, choice["digest"])
        np.testing.assert_allclose(restored.predict_proba(x_val), trials[name][idx][1], rtol=0, atol=1e-12)
    frozen = {"cleanup": audit, "models": selected, "primary": primary, "inputs": selection_inputs(),
              "test_start": str(TEST_START.date()), "test_end": str(TEST_END.date()),
              "seed": SEED, "repeats": REPEATS, "rule": "one unit if p * ht_draw_pinnacle > 1",
              "stress_net_payout_factor": .98}
    (RUN / "selection.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps({"cleanup": audit, "models": selected, "primary": primary}, indent=2))


def frozen_models():
    frozen = json.loads((RUN / "selection.json").read_text())
    if selection_inputs() != frozen["inputs"]:
        raise ValueError("Inputs changed after validation. Do not use the frozen models.")
    return {name: load_model(name, frozen["models"][name]["digest"]) for name in NAMES}


def _predict(models, rows, history):
    from src.candidates import features

    x = features(rows, history)
    return {name: model.predict_proba(x) for name, model in models.items()}


def verify_missing_flags(held, raw):
    """Resolve absent flags only with unique raw half-time scores and prices."""
    missing = held.ft_only.isna()
    facts = ["HTHG", "HTAG", *PRICES]
    unknown = held.loc[missing, KEY + facts].copy()
    # One V2 team name contains UTF-8 bytes read as Latin-1. Retain the
    # original V2 identifier for the reference comparison and prior history.
    def repair(name):
        try:
            return name.encode("latin-1").decode("utf-8")
        except UnicodeError:
            return name

    for column in ("HomeTeam", "AwayTeam"):
        unknown[column] = unknown[column].map(repair)
    pairs = unknown.merge(raw, on=KEY, how="left", validate="one_to_one", suffixes=("", "_raw"))
    for column in facts:
        if pairs[column].isna().any() or not pairs[column].eq(pairs[column + "_raw"]).fillna(False).all():
            raise ValueError(f"Raw evidence absent or inconsistent for {column}")
    result = held.copy()
    result.loc[missing, "ft_only"] = False
    return result


def check_reference_flags(held):
    if not held.ft_only.isna().any():
        return held, {}
    paths = sorted(Path("data/raw_all").glob("*/2526.csv"))
    if not paths:
        raise FileNotFoundError("Missing 2025/26 raw files for the unflagged reference fixtures")
    columns = ["Date", "Div", "HomeTeam", "AwayTeam", "HTHG", "HTAG", *PRICES]
    raw = pd.concat([pd.read_csv(path, usecols=columns, encoding="utf-8-sig") for path in paths],
                    ignore_index=True).rename(columns={"Div": "league"})
    raw["Date"] = pd.to_datetime(raw.Date, format="%d/%m/%Y", errors="raise")
    return verify_missing_flags(held, raw), {str(path): digest(path) for path in paths}


def replay():
    """Forecast the frozen test period once. Keep all outputs for later analysis."""
    from src import backtest, evaluate
    from src.clean_matches import clean_matches
    from src.history import BUNDLED
    from src.quote_matches import load_quotes

    models = frozen_models()
    output = RUN / "replay"
    if output.exists():
        raise FileExistsError("The replay already exists. Use the report command.")
    train = pd.read_parquet(RUN / "train.parquet")
    val = pd.read_parquet(RUN / "validation.parquet")
    first, validation, reference = evaluate.load_reference()
    held = pd.read_parquet(BUNDLED, columns=COLUMNS,
                           filters=[("Date", ">=", TEST_START), ("Date", "<=", TEST_END)])
    unflagged = int(held.ft_only.isna().sum())
    held, sources = check_reference_flags(held)
    kept, rejected = clean_matches(held)
    kept.index = match_ids(kept)
    if not reference.match.isin(kept.index).all():
        raise ValueError("Cannot reconstruct every reference fixture from clean inputs")
    test = kept.loc[reference.match].reset_index(drop=True)
    np.testing.assert_array_equal(test.y_ht_draw, reference.result)
    matched, unmatched = load_quotes(test[KEY])
    if matched.empty or matched.snapshot_ts.min().tz_localize(None) < TEST_START:
        raise ValueError("Need eligible post-validation quote snapshots")
    # Only previous days can enter the features. Keep the match date for identity.
    history = pd.concat([train, val, kept], ignore_index=True)
    quote_inputs = matched[KEY].copy()
    quote_inputs[PRICES] = matched[["ft_home", "ft_draw", "ft_away"]].to_numpy()
    quote_inputs["as_of"] = matched.snapshot_ts.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    output.mkdir()
    predictions = _predict(models, test[KEY + PRICES], history)
    candidate_table = pd.DataFrame({"match": match_ids(test), **predictions})
    scored = attach_candidates(reference, candidate_table)
    for name, frame in (("train", first), ("validation", validation), ("test", scored)):
        frame.to_parquet(output / f"{name}.parquet", index=False)
    rejected.to_csv(output / "history_rejected.csv", index=False)
    unmatched.to_csv(output / "quotes_rejected.csv", index=False)

    # Freeze all forecasts before attaching half-time outcomes. Never substitute
    # a match-day Bet365 price for the timestamped Pinnacle inputs here.
    forecast = _predict(models, quote_inputs, history)
    curve = evaluate.fit_market(pd.DataFrame({"market": evaluate.market_probability(val),
                                             "result": val.y_ht_draw}))
    matched["Market"] = np.clip(curve.predict(evaluate.market_probability(quote_inputs)), .01, .99)
    for name, p in forecast.items():
        matched[name] = p
    rows = matched.merge(test[KEY + ["HTHG", "HTAG"]], on=KEY, validate="one_to_one", how="left")
    if rows.HTHG.isna().any() or rows.HTAG.isna().any():
        raise ValueError("Missing verified half-time score")
    rows.to_parquet(output / "quotes.parquet", index=False)
    ledgers = []
    for name in ("Market", *NAMES):
        ledger = backtest.settle(rows, name)
        if len(ledger) != len(rows):
            raise ValueError("Quote and settled populations differ")
        ledgers.append(ledger.assign(model=name))
    pd.concat(ledgers, ignore_index=True).to_csv(output / "ledger.csv", index=False)
    audit = {"test": len(test), "eligible": len(rows), "history_rejects": rejected.reason.value_counts().to_dict(),
             "verified_missing_flags": unflagged, "raw_sources": sources,
             "selection": digest(RUN / "selection.json"),
             "quote_rejects": unmatched.reason.value_counts().to_dict(),
             "leagues": rows.league.value_counts().to_dict(),
             "months": rows.commence_time.dt.strftime("%Y-%m").value_counts().sort_index().to_dict(),
             "files": {f.name: digest(f) for f in sorted(output.iterdir())}}
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["select", "replay", "report"])
    action = parser.parse_args().action
    if action == "select":
        select()
    elif action == "replay":
        replay()
    else:
        from src.experiment_report import render
        print(render())


if __name__ == "__main__":
    main()
