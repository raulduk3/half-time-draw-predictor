"""Separate public opening prices from timestamped movements and sealed results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import backtest, evaluate
from src.experiments import RUN, digest
from src.quote_matches import QUOTE_FOLDER

SOURCE = Path("models/experiments/public_asian")
FILES = json.loads(Path(__file__).with_name("holdout_sources.json").read_text())
OUT = Path("data/processed/independent")
HISTORY_END = pd.Timestamp("2026-02-23", tz="UTC")
START = pd.Timestamp("2026-03-03", tz="UTC")
END = pd.Timestamp("2026-12-15", tz="UTC")
SHARED = set("ENG_CH ENG_PL ESP_LL FRA_L1 GER_BL ITA_SA JPN KOR NED USA SWE AUS".split())
FT = ["Ft1X2_01", "Ft1X2_02", "Ft1X2_03"]
HT = ["Ht1X2_01", "Ht1X2_02", "Ht1X2_03"]
IDENTITY = ["League", "Match", "Start Time"]
TIMED = ["Match_ID", "Competition_Code", "Kickoff_UTC", "Home_Team", "Away_Team"]
RULES = ("Market", "Adjusted")


def independent(times):
    return times.ge(START) & times.lt(END)


def valid_prices(frame, columns):
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return (np.isfinite(values) & (values > 1)).all(axis=1)


def probability(frame, columns):
    if not valid_prices(frame, columns).all():
        raise ValueError("Incomplete decimal prices")
    inverse = 1 / frame[columns].to_numpy(float)
    return inverse[:, 1] / inverse.sum(axis=1)


def sources(group, columns):
    frames = []
    for name, meta in FILES.items():
        if meta["group"] != group:
            continue
        path = SOURCE / name
        if digest(path) != meta["sha256"]:
            raise ValueError(f"Source changed: {name}")
        frame = pd.read_csv(path, usecols=columns)
        frame["source"] = name
        frame["source_row"] = np.arange(len(frame))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def opening_prices(frame):
    rows = frame[IDENTITY + FT + HT + ["source", "source_row"]].copy()
    rows["commence_time"] = (pd.to_datetime(rows["Start Time"]).dt.tz_localize("Asia/Singapore")
                             .dt.tz_convert("UTC"))
    rows["day"] = rows.commence_time.dt.normalize()
    unique = ~rows.duplicated(["day", "Match"], keep=False)
    keep = unique & independent(rows.commence_time) & valid_prices(rows, FT + HT)
    rows = rows.loc[keep & rows[IDENTITY].notna().all(axis=1)].copy()
    rows["event_id"] = rows.League + "|" + rows.Match + "|" + rows["Start Time"]
    rows["price"] = rows.Ht1X2_02
    rows["early"] = probability(rows, FT)
    return rows


def ordered(early, later, decision, kickoff):
    """Never use a full-time change at or after the half-time quote."""
    return (early < later) & (later < decision) & (decision < kickoff)


def movement_prices(frame):
    columns = [f"Bet365_{period}_1X2_{point}_{field}" for period in ("FT", "HT")
               for point in ("Open", "Close") for field in ("Home", "Draw", "Away", "Time")]
    rows = frame[TIMED + columns + ["source", "source_row"]].copy()
    for col in ["Kickoff_UTC", *columns[3::4]]:
        utc = rows[col].astype("string").str.endswith(("Z", "+00:00"))
        rows[col] = pd.to_datetime(rows[col].where(utc), utc=True, errors="coerce")
    rows = rows.drop_duplicates(TIMED + columns)
    unique = ~rows.duplicated("Match_ID", keep=False) & ~rows.duplicated(TIMED[1:], keep=False)
    fo, fc, ho, hc = (rows[c] for c in columns[3::4])
    good = unique & rows[TIMED].notna().all(axis=1) & valid_prices(rows, [c for c in columns if not c.endswith("Time")])
    good &= independent(fo) & independent(ho) & independent(rows.Kickoff_UTC)
    good &= (fo < fc) & (fc < rows.Kickoff_UTC) & (ho < hc) & (hc < rows.Kickoff_UTC)
    distinct = good & ~rows.Competition_Code.isin(SHARED)
    use = distinct & ordered(fo, fc, hc, rows.Kickoff_UTC)
    audit = {"raw": len(frame), "distinct_ids": frame.Match_ID.nunique(),
             "later_pairs": int(good.sum()), "separate_competitions": int(distinct.sum()),
             "changed_ht_draw": int((good & rows[columns[9]].ne(rows[columns[13]])).sum()),
             "ordered": int(use.sum())}
    rows = rows.loc[use].copy()
    rows["commence_time"] = rows.Kickoff_UTC
    rows["event_id"] = rows.Match_ID.astype(str)
    rows["price"] = rows[columns[13]]
    rows["early"] = probability(rows, columns[:3])
    rows["late"] = probability(rows, columns[4:7])
    return rows, audit


def historical_change(path):
    """One first-to-last pair per event. No outcomes enter the drift estimate."""
    prices = pd.DataFrame(json.loads(path.read_text()))
    keys = ["event_id", "league", "home_team", "away_team", "commence_time"]
    prices["commence_time"] = pd.to_datetime(prices.commence_time, utc=True)
    prices["snapshot_ts"] = pd.to_datetime(prices.snapshot_ts, utc=True)
    before = (prices.snapshot_ts < prices.commence_time) & (prices.commence_time < HISTORY_END)
    prices = prices.loc[before].copy()
    cols = ["home", "draw", "away"]
    prices[cols] = pd.DataFrame([x.get("pinnacle", {}) for x in prices.bookmaker_odds],
                               index=prices.index)[cols]
    keep = valid_prices(prices, cols) & ~prices.duplicated(keys + ["snapshot_ts"], keep=False)
    prices = prices.loc[keep].sort_values("snapshot_ts")
    prices["p"] = probability(prices, cols)
    pairs = prices.groupby(keys).p.agg(["first", "last", "size"]).reset_index()
    pairs = pairs.loc[(pairs["size"] >= 2) & ~pairs.event_id.duplicated(keep=False)]
    slope, intercept = np.polyfit(pairs["first"], pairs["last"], 1)
    return {"events": len(pairs), "last_kickoff": str(pairs.commence_time.max()),
            "slope": float(slope), "intercept": float(intercept)}


def decisions(rows, curve, adjusted):
    if rows.event_id.duplicated().any() or not independent(rows.commence_time).all():
        raise ValueError("Repeated or out-of-period event")
    frozen = rows.copy()
    for name, p in zip(RULES, (rows.early, adjusted)):
        frozen[name] = np.clip(curve.predict(p), .01, .99)
        frozen[name + "_stake"] = backtest.stakes(frozen[name], frozen.price)
    return frozen


def freeze():
    if OUT.exists():
        raise FileExistsError("Preserve the frozen run. Use report or settle.")
    val_path = RUN / "validation.parquet"
    archive = QUOTE_FOLDER / "historical_h2h_odds.json"
    inputs = json.loads((RUN / "selection.json").read_text())["inputs"]
    for path in (val_path, archive):
        if digest(path) != inputs[str(path.resolve().relative_to(Path.cwd()))]:
            raise ValueError(f"Stage 3 input changed: {path}")
    validation = pd.read_parquet(val_path)
    if validation.Date.max() >= pd.Timestamp("2022-04-30"):
        raise ValueError("Calibration reaches test period")
    curve = evaluate.fit_market(pd.DataFrame({"market": evaluate.market_probability(validation),
                                               "result": validation.y_ht_draw}))
    drift = historical_change(archive)
    raw = sources("opening", IDENTITY + FT + HT)
    sg = opening_prices(raw)
    timed, checks = movement_prices(sources("movement", lambda c: c in TIMED or
                                           c.startswith(("Bet365_FT_1X2_", "Bet365_HT_1X2_"))))
    plans = {"opening": decisions(sg, curve, sg.early * drift["slope"] + drift["intercept"]),
             "movement": decisions(timed, curve, timed.late)}
    manifest = {"primary": "opening / Adjusted", "drift": drift, "opening_raw": len(raw),
                "movement": checks, "seed": 42, "repeats": 2000,
                "criterion": "95% lower limits above zero for net units and stressed units",
                "files": {}}
    OUT.mkdir(parents=True)
    for name, plan in plans.items():
        path = OUT / f"{name}.parquet"
        plan.to_parquet(path, index=False)
        manifest["files"][name] = {"sha256": digest(path), "fixtures": len(plan),
                                   "bets": {rule: int(plan[rule + "_stake"].sum()) for rule in RULES}}
    (OUT / "freeze.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def outcomes(group):
    if group == "opening":
        rows = sources(group, ["Result"])
        # Exclude incomplete and postponed matches. Only HT goals settle a stake.
        goals = rows.Result.str.extract(r"^HT:(\d+)-(\d+), FT:\d+-\d+$")
        rows[["HTHG", "HTAG"]] = goals.astype(float)
    else:
        rows = sources(group, ["Home_Goals_HT", "Away_Goals_HT"])
        rows = rows.rename(columns={"Home_Goals_HT": "HTHG", "Away_Goals_HT": "HTAG"})
    return rows[["source", "source_row", "HTHG", "HTAG"]]


def settlement(plan, scores):
    """Settle exactly the saved stakes, including losses. Reject changed decisions."""
    if plan.event_id.duplicated().any():
        raise ValueError("Repeated event")
    rows = plan.merge(scores, on=["source", "source_row"], how="left", validate="one_to_one",
                      indicator=True)
    if not rows._merge.eq("both").all():
        raise ValueError("Missing source row")
    goals = rows[["HTHG", "HTAG"]].to_numpy(float)
    valid = (np.isfinite(goals) & (goals >= 0) & (goals == np.floor(goals))).all(axis=1)
    draws = rows.HTHG.eq(rows.HTAG)
    ledger = []
    for rule in RULES:
        stake = rows[rule + "_stake"]
        if not np.array_equal(stake, backtest.stakes(rows[rule], rows.price)):
            raise ValueError("Frozen stake changed")
        result = rows[["event_id", "source", "source_row", "commence_time", "price",
                       "HTHG", "HTAG"]].copy()
        result["rule"] = rule
        result["forecast"] = rows[rule]
        result["stake"] = stake
        result["draw"] = draws.where(valid)
        result["net"] = (stake * np.where(draws, rows.price - 1., -1.)).where(valid)
        result["stress"] = (stake * np.where(draws, (rows.price - 1.) * .98, -1.)).where(valid)
        ledger.append(result)
    return pd.concat(ledger, ignore_index=True)


def settle():
    freeze_path = OUT / "freeze.json"
    if digest(freeze_path) != digest(Path("docs/holdout-freeze.json")):
        raise ValueError("Unexpected freeze manifest")
    files = json.loads(freeze_path.read_text())["files"]
    plans = {}
    for group, details in files.items():
        path = OUT / f"{group}.parquet"
        if digest(path) != details["sha256"]:
            raise ValueError("Decision file changed")
        plans[group] = pd.read_parquet(path)
    if (OUT / "ledger.parquet").exists():
        raise FileExistsError("Already settled. Use report.")
    frames = [settlement(plan, outcomes(group)).assign(sample=group) for group, plan in plans.items()]
    ledger = pd.concat(frames, ignore_index=True)
    path = OUT / "ledger.parquet"
    with path.open("xb") as output:
        ledger.to_parquet(output, index=False)
    (OUT / "ledger.sha256").write_text(digest(path) + "\n")
    print("Ledger rows and SHA256", len(ledger), digest(path))


def summarize(ledger, manifest):
    for sample, frame in ledger.groupby("sample", sort=False):
        settled = frame[frame.net.notna()]
        ledgers = {r: settled[settled.rule.eq(r)].reset_index(drop=True) for r in RULES}
        stats = backtest.paired(ledgers, seed=manifest["seed"], repeats=manifest["repeats"])
        print(sample, "eligible", frame.event_id.nunique(), "settled", settled.event_id.nunique(),
              "days", len(backtest.daily(ledgers["Market"])), "first", settled.commence_time.min(),
              "last", settled.commence_time.max())
        for rule, bets in ledgers.items():
            print(rule, "stakes", bets.stake.sum(), "wins", int(bets.loc[bets.stake.eq(1), "draw"].sum()),
                  "Brier", round(float(((bets.forecast - bets.draw.astype(float))**2).mean()), 6))
            for metric in ("net", "return", "drawdown", "stress", "net_delta", "return_delta"):
                e = stats[rule][metric]
                print(f"  {metric} {e.value:.6f} [{e.low:.6f}, {e.high:.6f}] valid {e.valid}")
        primary = stats["Adjusted"]
        passed = all(primary[key].low > 0 for key in ("net", "stress"))
        print("Lower limits both positive:", passed)


def report():
    path = OUT / "ledger.parquet"
    if digest(path) != (OUT / "ledger.sha256").read_text().strip():
        raise ValueError("Ledger changed")
    manifest = json.loads(Path("docs/holdout-freeze.json").read_text())
    summarize(pd.read_parquet(path), manifest)


if __name__ == "__main__":
    actions = {"freeze": freeze, "settle": settle, "report": report}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
