"""Build the probability and settlement reports from the frozen replay only."""

import json

import numpy as np
import pandas as pd

from src import backtest
from src import evaluate as ev
from src.experiments import RUN, NAMES, digest


def units(estimate, scale=1):
    def fmt(x):
        return f"{x * scale:.3f}" if np.isfinite(x) else "unavailable"

    return f"{fmt(estimate.value)} [{fmt(estimate.low)}, {fmt(estimate.high)}]"


def return_verdict(delta):
    if not delta.valid or not np.isfinite(delta.value):
        return "unavailable"
    if delta.low <= 0 <= delta.high:
        return "no difference shown"
    return "better" if delta.low > 0 else "worse"


def settlement_report(ledgers, stats, audit, primary):
    yield "## Historical half-time prices"
    yield (f"The selection step chose candidate {primary} before the replay. "
           "The other candidates are exploratory. The quotes cover only a subset of the probability comparison.")
    yield (f"The archive supplied {audit['eligible']:,} eligible events out of "
           f"{audit['eligible'] + sum(audit['quote_rejects'].values()):,} half-time records. "
           "Each accepted event has one exact fixture and one Pinnacle snapshot for both markets. "
           "The snapshot precedes kickoff by at most seven days. The name map uses explicit league aliases.")
    yield ev._table(["Reason outside the replay", "Events"], audit["quote_rejects"].items())
    yield ev._table(["League", "Eligible events"], sorted(audit["leagues"].items()))
    yield ev._table(["Kickoff month (UTC)", "Eligible events"], audit["months"].items())
    yield ("The forecast uses Pinnacle full-time prices at the snapshot. Settlement uses the Pinnacle half-time draw price. "
           "A rule stakes one hypothetical unit when the forecast times that price exceeds one. "
           "A win earns the decimal price minus one unit. A loss costs one unit. "
           "The stress check reduces the net payout on wins by 2% and keeps the same bets.")
    yield ("The main calculation assumes acceptance at the recorded price without fees. "
           "The archive cannot establish execution, limits or liquidity. The prices cover selected months and leagues. "
           "The sample cannot establish future returns.")
    yield ("Brackets show paired 95% percentile intervals. Each replicate resamples UTC kickoff dates with replacement. "
           "Drawdown is the largest decline from a previous peak in cumulative units at day end, with an initial balance of zero. "
           "The grouped bootstrap preserves fixtures within each day. It cannot capture dependence across days.")
    entries = []
    comparisons = []
    for name, ledger in ledgers.items():
        row = stats[name]
        wins = int(ledger.loc[ledger.stake.eq(1), "draw"].sum())
        entries.append([name, int(row["stake"].value), wins, units(row["net"]),
                        units(row["return"], 100), units(row["drawdown"]), units(row["stress"]),
                        row["return"].valid])
        if name != "Market":
            delta = row["return_delta"]
            comparisons.append([name, units(row["net_delta"]), units(delta, 100),
                                return_verdict(delta), delta.valid])
    yield ev._table(["Rule", "Bets / units staked", "Wins", "Net units", "Return (%)",
                     "Drawdown (units)", "Stress net units", "Valid returns"], entries)
    yield ("The comparison subtracts the calibrated market rule from each candidate. "
           "A return difference requires a nonzero stake for both rules. Positive differences favor the candidate.")
    yield ev._table(["Rule", "Net difference (units)", "Return difference (percentage points)",
                     "Return comparison", "Valid pairs"], comparisons)


def render():
    folder = RUN / "replay"
    frozen = json.loads((RUN / "selection.json").read_text())
    audit = json.loads((folder / "audit.json").read_text())
    if digest(RUN / "selection.json") != audit["selection"]:
        raise ValueError("The selection record changed since the replay")
    for name, checksum in audit["files"].items():
        if digest(folder / name) != checksum:
            raise ValueError(f"Replay file changed: {name}")
    models = [f"Candidate {name}" for name in NAMES]
    tables = [pd.read_parquet(folder / f"{part}.parquet") for part in ("train", "validation", "test")]
    config = {"seed": frozen["seed"], "repeats": frozen["repeats"]}
    results = ev.evaluate(*tables, models, **config)
    ledger = pd.read_csv(folder / "ledger.csv", dtype={"event_id": str}, float_precision="round_trip")
    ledgers = {name: ledger.loc[ledger.model.eq(name)].reset_index(drop=True) for name in ("Market", *NAMES)}
    stats = backtest.paired(ledgers, **config)
    primary = frozen["primary"]
    full = results.groups[0]
    parts = ["# Stage 3 candidate comparison",
             f"Validation selected candidate {primary}. The probability comparison covers {full.n:,} reference matches. "
             "The settlement replay is a separate exercise with fewer fixtures and different price inputs.",
             "## Candidate results"]
    scores = []
    for name in [*ev.BASELINES, *models]:
        scores.append([name, *[f"{full.scores[name][metric].value:.6f}" for metric in ev.METRICS]])
    parts.append(ev._table(["Forecast", *ev.METRICS], scores))
    parts.extend(settlement_report(ledgers, stats, audit, primary))
    parts.extend(["## Reproduction",
                  "Run the first two commands only in a fresh experiment directory. The last command uses the saved replay. "
                  "The replay preserves the original Stage 2 results and match order.",
                  "```sh\nsource .venv/bin/activate && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m src.experiments select\n"
                  "source .venv/bin/activate && python -m src.experiments replay\n"
                  "source .venv/bin/activate && python -m src.experiments report\n```",
                  "## Data and model selection",
                  "The cleanup keeps the original source files. It rejects incomplete half-time scores, proxy records, "
                  "ambiguous fixtures, invalid prices and inconsistent labels before candidate fits. "
                  "The clean tables and rejection logs are under models/experiments/stage3/."])
    parts.append(ev._table(["Candidate period", "First", "Last", "Source rows", "Kept", "Excluded by reason"],
                          [[key, v["first"], v["last"], v["input"], v["accepted"],
                            ", ".join(f"{n} {why}" for why, n in v["reasons"].items()) or "None"]
                           for key, v in frozen["cleanup"].items()]))
    parts.extend(["The candidates use separate calendar dates for train, validation and test. "
                  "The probability baselines retain the original Stage 2 rows and shared dates. "
                  "For the price replay, the market curve uses the clean validation period only.",
                  f"The test history includes {audit['verified_missing_flags']:,} rows with absent proxy flags. "
                  f"The replay checked these fixtures against {len(audit['raw_sources'])} local 2025/26 CSV files. "
                  "Each check requires a unique date, league and team pair, equal half-time scores across sources "
                  "and all three identical Bet365 prices. The raw check repairs a character encoding mismatch for identity only. "
                  "The original reference identifiers stay intact.",
                  ev._table(["Excluded from test history", "Rows"], audit["history_rejects"].items()),
                  "A uses logistic recalibration. B adds a league adjustment. C uses splines for draw odds and favorite strength. "
                  "D estimates a scoreless half and a draw conditional on a goal separately. "
                  "Team statistics exclude the forecast date and all later dates. For quotes, the snapshot sets that cutoff.",
                  "The smallest validation Brier score selects each setting and the primary candidate. "
                  "Ties favor the first setting and then the simplest candidate. No return enters selection. "
                  "The historical period was already visible in Stage 2. This is not an independent forward test."])
    trials = []
    for name, choice in frozen["models"].items():
        for trial in choice["trials"]:
            trials.append([name, json.dumps(trial["setting"], sort_keys=True), f"{trial['brier']:.9f}",
                           "yes" if choice["setting"] == trial["setting"] else ""])
    parts.append(ev._table(["Candidate", "Settings", "Validation Brier", "Selected"], trials))
    parts.extend(["## Probability methods",
                  f"Each group uses {results.repeats:,} paired match samples with seed {results.seed}. "
                  "The price replay uses the same count and seed with whole dates. "
                  "Each group has the same rows for all forecasts. Higher AUC and lower Brier score and log loss are better. "
                  "The probability inputs use the stored Bet365 prices. Their exact quote times are unverified.",
                  "The baseline forecasts are the train rate, train rate by league and market curve from validation. "
                  "The main difference subtracts the best observed baseline per group and metric. "
                  "The sensitivity check selects the best baseline within each sample. "
                  "An interval that includes zero gives “no difference shown”. "
                  "Intervals have no adjustment for multiple comparisons. Empty bins and single-class AUC have no estimate.",
                  "The separate group after validation excludes the last validation date. "
                  "The other groups use the original test rows. All intervals are conditional on fixed forecasts."])
    for group in results.groups:
        parts.extend(ev._group_report(group, results.repeats))
    return "\n\n".join(parts)
