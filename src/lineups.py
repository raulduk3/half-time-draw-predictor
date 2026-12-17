"""Two independent pre-kickoff checks. Never submit a lineup decision to the paper trial."""

from datetime import UTC, datetime, timedelta
import json
import re
import subprocess

from src import agent_trial as trial, daily, lineup_feed
from src.prematch import fields, instant, sourced

ROOT = trial.STATE / "lineups"
HOUR = timedelta(hours=1)


def window(game, now):
    left = instant(game["kickoff"]) - now
    if timedelta() < left <= HOUR:
        return "early" if left > HOUR / 2 else "late"


def slot(game, phase):
    return ROOT / trial.checksum([game["id"], game["kickoff"]]) / phase


def evidence(sheet, game, now):
    fields(sheet, {"fixture", "kickoff", "source", "published_at", "observed_at", "starters"})
    sourced(sheet, game["fixture"])
    kick = instant(game["kickoff"])
    if (instant(sheet["kickoff"]) != kick or not kick - 2 * HOUR <= instant(sheet["published_at"])
            <= instant(sheet["observed_at"]) <= now < kick):
        raise ValueError("Require a dated pre-match team sheet for this kickoff")
    lineup_feed.check_starters(sheet["starters"], game)


def request(game, phase, zone, schedules):
    try:
        lead = lineup_feed.lookup(game, schedules)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        lead = {"status": f"ESPN unavailable: {exc}"}
    item = {"game": game, "window": phase, "zone": zone, "lead": lead}
    original = trial.ROOT / "forecasts" / (game["id"] + ".json")
    if original.exists():
        prior = trial.read(original)
        if instant(prior["observed_at"]) < instant(game["observed_at"]):
            item["original"] = {k: prior[k] for k in ("observed_at", "price", "stage3_a", "break_even")}
    token = trial.checksum(item)
    path = ROOT / "requests" / f"{token}.json"
    try:
        trial.seal(path, item)
    except FileExistsError:
        if trial.read(path) != item:
            raise ValueError("Conflicting lineup request")
    return dict(item, token=token)


def review(submission, zone, required=None):
    fields(submission, {"agent", "decisions"})
    agent, rows = submission["agent"], submission["decisions"]
    if not isinstance(agent, str) or not agent.strip() or not isinstance(rows, list) or not rows:
        raise ValueError("Supply a reviewer and decisions")
    now = datetime.now(UTC)
    pending = {}
    for row in rows:
        fields(row, {"token", "action", "reason"}, {"sheet", "against"})
        token = row["token"]
        if not re.fullmatch("[0-9a-f]{64}", token):
            raise ValueError("Invalid request token")
        item = trial.read(ROOT / "requests" / f"{token}.json")
        game = item["game"]
        phase = item["window"]
        if (trial.checksum(item) != token or item["zone"] != zone or window(game, now) != phase
                or not timedelta() <= now - instant(game["observed_at"]) <= trial.AGE):
            raise ValueError("Wrong zone, expired quote or closed lineup window")
        path = slot(game, phase) / "decision.json"
        if path.exists() or path in pending:
            raise ValueError("Duplicate lineup decision")
        if (row["action"] not in ("keep", "reject") or not isinstance(row["reason"], str)
                or not row["reason"].strip()):
            raise ValueError("Supply keep or reject and a reason")
        if "sheet" in row:
            evidence(row["sheet"], game, now)
        if row["action"] == "keep" and ("sheet" not in row or not row.get("against", "").strip()):
            raise ValueError("A keep requires both lineups and the strongest contrary evidence")
        pending[path] = dict(row, agent=agent, reviewed_at=now.isoformat(), game=game)
    if required is not None and {r["token"] for r in rows} != required:
        raise ValueError("Review only the requested batch")
    for path, decision in pending.items():
        trial.seal(path, decision)
    return scan(zone)


def apply_decision(game, decision, now):
    if decision["game"]["fixture"] != game["fixture"]:
        raise ValueError("Lineup decision does not match the fixture")
    if decision["action"] == "reject":
        return decision["reason"]
    reviewed = instant(decision["reviewed_at"])
    if (not daily.same_offer(decision["game"], game)
            or not reviewed < instant(game["observed_at"]) <= now
            or now - reviewed > trial.AGE):
        return "No fresh matching offer after the review, or the review expired."
    game["recommendation"] = "BET"
    return decision["reason"]


def scan(zone, reviewer=None):
    board = daily.board(zone, lineup_window=HOUR)
    requests, schedules, batch, decisions = [], {}, [], {}
    for game in board["ranked"]:
        phase = window(game, datetime.now(UTC))
        if not phase:
            continue
        folder = slot(game, phase)
        path = folder / "decision.json"
        if path.exists():
            decisions[game["id"]] = trial.read(path)
        elif game["selected"]:
            item = request(game, phase, zone, schedules)
            requests.append(item)
            if reviewer:
                try:
                    trial.seal(folder / "attempt.json", {"token": item["token"]})
                except FileExistsError:
                    continue
                batch.append(item)

    now = datetime.now(UTC)

    def current(game):
        if timedelta() <= now - instant(game["observed_at"]) <= trial.AGE:
            return window(game, now)

    requests = [r for r in requests if current(r["game"]) == r["window"]]
    batch = [r for r in batch if r in requests]
    if batch:
        try:
            result = subprocess.run([reviewer], input=json.dumps({"requests": batch}),
                                    capture_output=True, encoding="utf-8", check=True, timeout=120)
            return review(json.loads(result.stdout), zone, {r["token"] for r in batch})
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, AttributeError) as exc:
            board["errors"].append(f"Reviewer unavailable or invalid: {exc}")
            now = datetime.now(UTC)
            requests = [r for r in requests if current(r["game"]) == r["window"]]

    checked = []
    for game in board["ranked"]:
        if not current(game):
            continue
        decision = decisions.get(game["id"])
        if not game["selected"]:
            game["reason"] = "Stage 3 A does not clear break-even."
        elif decision and window(game, now) == window(game, instant(decision["reviewed_at"])):
            game["reason"] = apply_decision(game, decision, now)
        else:
            game["reason"] = "No decision with verified lineups for this window."
        checked.append(game)
    output = trial.shortlist(checked)
    for row in output["passes"] + output["picks"]:
        row["window"] = window(row, now)
    for pick in output["picks"]:
        decision = decisions[pick["id"]]
        kick = instant(pick["kickoff"])
        end = kick - HOUR / 2 if pick["window"] == "early" else kick
        expires = min(instant(decision["reviewed_at"]) + trial.AGE, end)
        pick.update(against=decision["against"], sheet=decision["sheet"], agent=decision["agent"],
                    expires_at=expires.isoformat())
    return {**output, "as_of": now.isoformat(), "zone": zone, "requests": requests,
            "errors": board["errors"], "skipped": board["skipped"],
            "restricted": len(board["restricted"]), "exchanges": len(board["exchanges"])}
