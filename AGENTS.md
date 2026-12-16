# Instructions for agents

This file is for each agent and each person that works in this repository. It holds what no other
file of the repository states.

The settings of the project are not in this file: the project record holds them. Print them with
`raspy-project brief`.

## Commands

Use Python 3.12. Run each command from the top folder of the repository, with the virtual
environment active (`source .venv/bin/activate`).

| Task | Command |
| --- | --- |
| Install | `python3.12 -m venv .venv && source .venv/bin/activate && python -m pip install -r requirements.txt` |
| Run | `python src/scan_v4.py --demo --show-pass` |
| Tests | `python -m unittest discover -s tests` |
| Full check | `python -m unittest discover -s tests` |

The run command is the offline demo. It calls no service.

## Boundaries

- Folders that an agent does not change: `models/v4/` (the saved models; `python src/train_v4.py`
  replaces them), `models/experiments/` (the frozen experiment) and the supplied history
  `data/processed/mega_dataset_v2.parquet`.
- Commands that cost money or call a service: `src/odds_api.py` and `src/pull_ht_odds.py` call the
  odds service and use its quota. `src/update_data.py`, `src/picks.py` and `src/scan_v4.py`
  (without `--demo` or `--no-fetch`) download files from the results site. `src/fbref_scraper.py`
  and `src/scrape_understat_current.py` read web pages.
- Data that Git ignores and the code needs: `.venv/`, `data/raw_all/` (the season files of the
  update), `data/processed/current/` (the local update), `models/experiments/` (the saved
  experiment), and the variable `ODDS_API_KEY` in the environment or in `.env`.

## Facts

- The specification is in `docs/spec/`. It holds only behavior that the code shows. Change it with
  `raspy-spec`, not by hand.
- A rule that a test disproves stays in the tests as an expected failure. It is no requirement.
  `docs/TRUTH.md` lists these rules.
- The bet tracker, the daily log, the clients of the odds service and the scrapers have no test
  and no item in the specification.
- Put no key in a tracked file. The key of the odds service comes from the environment.
- `docs/V5_ROADMAP.md` is a plan. It does not describe the code.
