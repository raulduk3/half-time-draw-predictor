"""Live diagnostics. Only forecasts selected on validation enter the research blend."""

import json
from math import isfinite, log
from pathlib import Path

from src.prematch import instant

PARAMETERS = json.loads(Path(__file__).with_name("team_parameters.json").read_text())
# SHA-256 from the original validation selection, independent of the private experiment folder.
FROZEN = Path(__file__).with_name("frozen")
DIGESTS = {
    "A": "e97194f9c2d0b4c2e220f6a1e2cc468dba9203b87738586d821d52aabf1896eb",
    "B": "392adcb260dc34fcc1f9323b11bf96af27d3b9b6a2f5c5de8a0688bda1bbdf08",
    "C": "028988b3d2ff3379877d7f8d440013267f45cef8c759d054f740df810bd3a72e",
    "D": "ba33d8defac3f62c2809e92a7470904aab6969e7d3ff02a8b02f3a5e7df6cbc8",
}
LEAGUES = {"E0", "F1", "I1", "SP1", "D1"}


def identify(result):
    try:
        league, teams, date = result["fixture"].split(" | ")
        home, away = teams.split(" v ")
    except ValueError:
        return None
    if (league not in LEAGUES or not home or not away or home == away
            or date[:10] != str(instant(result["kickoff"]).date())):
        return None
    return league, home, away


def stage_three(teams, prices, date):
    import pandas as pd
    from src import candidates, experiments
    from src.lineup_study import history
    from src.team_changes import VALIDATION

    league, home, away = teams
    row = pd.DataFrame([[pd.Timestamp(date), league, home, away, *prices]],
                       columns=experiments.KEY + experiments.PRICES)
    prior = history(False)
    features = candidates.features(row, prior[prior.Date < VALIDATION])
    models = {name: experiments.load_model(name, digest, FROZEN)
              for name, digest in DIGESTS.items()}
    return {key: float(model.predict_proba(features)[0]) for key, model in models.items()}


def legacy(teams, prices, cutoff, history_end=None, *, bundled=False):
    import pandas as pd
    from src.predict_v4 import V4Predictor

    league, home, away = teams
    from src.history import BUNDLED
    model = V4Predictor.load(mega_path=BUNDLED if bundled else None)
    day = pd.Timestamp(cutoff.date())
    if history_end is not None:
        day = min(day, pd.Timestamp(history_end.date()))
    if model.data_freshness() >= day:
        raise ValueError("V4 history reaches decision date")
    known = model.mega_df.loc[model.mega_df.league.eq(league)]
    if not {home, away} <= set(known.HomeTeam) | set(known.AwayTeam):
        raise ValueError("Unknown team in V4 league history")
    pred = model.predict(home, away, *prices, league=league, match_date=str(cutoff.date()))
    return {"V4_A": pred["model_a_prob"], "V4_B": pred["model_b_prob"]}


def venue_estimates(result, panel):
    parts = result["fixture"].split(" | ")
    if len(parts) != 3:
        return
    league, teams, day = parts
    if day != str(instant(result["kickoff"]).date()):
        return
    if league in {*LEAGUES, "E1", "N1"}:
        try:
            from src.half_models import reference
            model = reference(league)
            home, away = teams.split(" v ")
            estimates = model.predict(league, home, away, day)
            panel["probabilities"].update(estimates)
            panel["notes"].append(f"External methods use history through {model.last.date()}."
                                  if estimates else "No verified venue history for both clubs.")
        except (ValueError, OSError, RuntimeWarning, ImportError) as exc:
            panel["notes"].append(f"External methods unavailable: {exc}")


def diagnostic(result, *, replay=False, availability=None, history_end=None, bundled=False):
    """Keep the historical replay independent of local live models and current feeds."""
    p = result["ht_draw"]
    values = {"market": p}
    notes = []
    panel = {"probabilities": values, "notes": notes}
    if result["stage3_a_reference"]:
        values["A"] = result["stage3_a_reference"]["ht_draw"]
    if replay or instant(result["quotes"][-1]["observed_at"]).date().isoformat() < "2024-07-01":
        notes.append("Historical mode excludes current model files and team feeds.")
        return panel
    teams = identify(result)
    if not teams:
        venue_estimates(result, panel)
        notes.append("No supported fixture identity for team models.")
        return panel

    try:
        import pandas as pd
        from src.team_changes import predict
    except ImportError as error:
        notes.append(f"Optional team models unavailable: {error}")
        return panel

    inputs = pd.DataFrame([{"market_logit": log(p / (1 - p))}])
    values["calibrated"] = float(predict(inputs, PARAMETERS["all"]["calibrated"])[0])
    if teams[0] == "E0" and availability is not None:
        inputs = inputs.assign(**availability)
        values["injuries"] = float(predict(inputs, PARAMETERS["england"]["injuries"])[0])
        notes.append("FPL counts are diagnostic only. The injury model increased test error.")
    if result.get("changes"):
        inputs = inputs.assign(**result["changes"]["features"])
        values["lineup"] = float(predict(inputs, PARAMETERS["all"]["lineup"])[0])
        if "injuries" in values:
            values["joint"] = float(predict(inputs, PARAMETERS["england"]["joint"])[0])
        notes.append("Live FPL roles are broader than historical positions. Lineup estimates are diagnostic.")
    ft = result["quotes"][-1].get("ft_1x2")
    if ft is None:
        notes.append("Full-time prices unavailable.")
        return panel
    if result["book"].lower() != "bet365":
        notes.append("The historical models used Bet365 prices. Other sources are experimental.")
    cutoff = instant(result["as_of"])
    for name, run, time in (("Stage 3", stage_three, instant(result["kickoff"]).date()),
                            ("V4", legacy, cutoff)):
        try:
            if name == "V4":
                output = legacy(teams, ft, time, history_end, bundled=bundled)
            else:
                output = run(teams, ft, time)
            if not all(isfinite(x) and 0 <= x <= 1 for x in output.values()):
                raise ValueError("Invalid probability")
            values.update(output)
        except (OSError, ImportError, ValueError, KeyError, RuntimeError) as error:
            notes.append(f"{name} unavailable: {error}")
    if "ht_1x2" in result["quotes"][-1]:
        venue_estimates(result, panel)
    notes.append("V4 is diagnostic only. Earlier tests found feature and timing discrepancies.")
    return panel


def decision(panel, price):
    if not isfinite(price) or price <= 1:
        raise ValueError("Invalid half-time draw price")
    values = panel["probabilities"]
    weights = PARAMETERS["weights"]
    if not all(isfinite(w) and w >= 0 for w in weights.values()) or abs(sum(weights.values())-1) > 1e-9:
        raise ValueError("Invalid model weights")
    required = [key for key in weights if weights[key] > 0]
    blend = None
    reasons = []
    if all(name in values and isfinite(values[name]) and 0 <= values[name] <= 1 for name in required):
        blend = sum(weights[k] * values[k] for k in required)
        if blend * price <= 1:
            reasons.append("The research blend does not clear the gross break-even probability.")
    else:
        reasons.append("No complete validated input set for the blend.")
    reasons.append("The blend underperformed the direct market. No independently verified return.")
    return {"recommendation": "NO BET", "reasons": reasons, "gross_break_even": 1 / price,
            "research_blend": blend, "weights": weights if blend is not None else None}
