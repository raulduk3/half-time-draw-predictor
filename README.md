# Half-time draw predictor

Estimate the probability that a soccer match will be level at half-time. The predictor compares an estimate from full-time odds with an estimate from team statistics.

The [evaluation](docs/EVALUATION.md) compares each forecast with the calibrated market on 29,074 matches.
The [replay report](docs/STAGE3.md) settles hypothetical bets at recorded Pinnacle half-time prices on 723 fixtures.

## Install the full forecasting system

Use Python 3.12 with pip, virtual environments and an IANA time zone database.
Run this command from the project folder on a new machine.

```sh
python3.12 install.py
```

If you received the standalone installer, run `python3.12 half-time.pyz` instead.
On Windows, use `py -3.12` in place of `python3.12`.
Install only a copy from a trusted source. The saved models include Python pickle files.

The installer creates a private Python environment, installs the runtime dependencies and checks the model files against their recorded hashes.
It runs the full offline demo before it installs the command and skills.
It prints the absolute command path. Use that path if your shell cannot find `half-time`.

```sh
half-time --demo
half-time --today
half-time --lineups --zone Europe/London
```

The demo uses the saved models with synthetic odds, availability, lineups and player statistics.
It fixes the match history to the bundled version. It cannot create a pick or a trial entry.
The live commands require access to free public feeds. No account or AI key is necessary for the Python program.
The installer does not start a timer or an AI agent.

The full installation includes these forecasts.

- Stage 3 A, B, C and D use their original frozen settings. Model A screens all eligible singles.
- V4 A and B use the saved estimators and prior match history. V4 remains diagnostic.
- The panel also supports the calibrated market, venue Poisson and first-half Dixon–Coles estimates.
- Injury, lineup and joint estimates require verified inputs. The player simulation uses prior player statistics.
  See [the single-match instructions](.agents/skills/half-time-check/single.md).

The command runs only the models that support the given competition and inputs. Check `models.notes` for exclusions.
The scoreless study targets 0–0 only. Its research code stays separate from the live draw forecasts.
The installer omits private bets, local trials and experiment directories. Use the source checkout for historical experiments.

### Connect an agent

The installer places the command in `~/.local/bin` and the runtime in `~/.local/share/half-time-check`.
It copies the skill to `~/.agents/skills` and `~/.claude/skills`.
Use `/half-time-check` in [Claude Code](https://code.claude.com/docs/en/skills) or `/skill:half-time-check` in [Pi](https://pi.dev/docs/skills).
Other agents can read [SKILL.md](.agents/skills/half-time-check/SKILL.md) and call the same JSON command.
Use `--skills-dir PATH` to replace the default skill folders. Repeat that option for multiple clients.

The installer refuses to replace an existing command, runtime or skill. Use `--home PATH` for a separate installation.
Set `HALF_TIME_HOME` to a private, writable directory to isolate user records.
It defaults to `data/processed` in the runtime. Use the same location for the scan and review.

To distribute a standalone copy, run `python3.12 install.py --build half-time.pyz` in the checkout.
The archive contains the approved runtime files. The recipient needs an internet connection for Python dependencies.

## Check lineups before kickoff

Ask your agent to check lineups, or run `half-time --lineups` once.
The command checks today's upcoming singles in the next hour. The default zone is America/Chicago.
The early window covers more than 30 and up to 60 minutes before kickoff. The late window covers the last 30 minutes.
Only a positive Stage 3 A estimate at the current price can request review.

- `requests` contains eligible offers, forecasts and any earlier price from the daily trial.
  For mapped leagues, the tool checks ESPN for the same teams, competition, kickoff and pre-match status.
  ESPN can omit starters. Its retrieval time cannot establish when the teams published their lineups.
- The agent checks the official team sheet and submits its [decision](.agents/skills/half-time-check/lineups.md) to `half-time --lineup-review`.
  Python validates the fields, times and names. The reviewer must verify the source content.
  A keep needs a dated source, both starting elevens, a reason and the strongest contrary evidence.
- The command retrieves prices again. Only an unchanged offer after review can enter `picks`.
  Pass after `expires_at`, on a price change or at kickoff. No review means NO BET.
  Each window has its own record under `lineups/`. No lineup check writes to the paper trial or training data.

### Optional schedule

Run `half-time --lineups` twice an hour with any scheduler. Save stdout as JSON.
This command makes no AI calls. It retrieves prices and lineup leads. It cannot place a wager.
For example, on Linux with a user systemd session, install the [example units](examples/systemd).
Check the command path and time zone in the service first.

```sh
mkdir -p "$HOME/.config/systemd/user"
cp examples/systemd/half-time-lineups.* "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user enable --now half-time-lineups.timer
systemctl --user start half-time-lineups.service
cat "$HOME/.local/state/half-time-check/latest.json"
```

The timer runs at minutes 05 and 35 while the user service manager runs.
To stop it, run `systemctl --user disable --now half-time-lineups.timer`.
Always run a fresh check before you use a recommendation. The saved file can expire.

For unattended review, pass `--reviewer /absolute/path/to/program` to `--lineups`.
Use a trusted executable. It runs as your user and can consume your provider quota.
It receives one JSON object with a `requests` array on stdin. Return one [lineup review](.agents/skills/half-time-check/lineups.md) on stdout for the entire batch.
Use stderr for logs. The command allows 120 seconds and one automatic attempt per fixture, kickoff and window.
An error leaves the request available for manual review. The default schedule has no reviewer.

## Today's half-time draws

Ask an agent in this repository to use `$half-time-check` for today's games.
Any agent with local shell access can follow [the skill](.agents/skills/half-time-check/SKILL.md).
The agent supplies the football analysis. The command needs no AI key.
Use the existing Python environment from the project root.

```sh
./half-time
./half-time --report
```

The first command retrieves upcoming fixtures for the current Chicago date and returns JSON.
Use `./half-time --today --zone Europe/London` for a different time zone.
The bookmaker feeds are [sgodds](https://sgodds.com/football/current-odds) for Singapore Pools,
[Nesine](https://www.nesine.com/iddaa) and [Stake Argentina](https://pba.stake.bet.ar/sports/soccer).
The tool uses the public competition pages for selected Stake leagues. A page can omit fixtures.
The board keeps one single per known fixture. It selects the highest half-time draw price and uses
that bookmaker's full-time prices for Stage 3 A. The book name breaks ties.
The `alternatives` field lists the other quotes. Name matches use an explicit list of aliases.
Unknown translations can still split a match. Check the teams and kickoff before a paper review.
The `exchanges` field lists [Kalshi](https://docs.kalshi.com/api-reference/market/get-markets)
and [Polymarket](https://docs.polymarket.com/api-reference/sports/get-valid-sports-market-types)
separately. Their gross YES asks exclude fees. Polymarket uses separate requests for the two markets.
Exchange quotes cannot enter the paper trial. Counts per source can include the same fixture.
The sources cover a subset of games. Retrieval time cannot prove when a price changed or whether a bookmaker will accept it.
The tool excludes missing quotes, ambiguous fixtures and offers that require multiple selections from the single-bet trial.

The tool ranks singles by Stage 3 A probability times the half-time draw price minus one.
It records the first positive estimate per fixture in a local paper ledger.
Only the agent can reject a selection. It cannot add a bet or change its price.
The skill gives the JSON formats for `--review`, `--pending` and `--settle`.
The skill leads with each half-time draw pick, the price, kickoff and reason.
The daily scan and `--review` return `picks` and `passes`. The review response covers only the submitted decisions.
The daily skill returns `BET` for a real-money recommendation or `NO BET` if no match qualifies.
Stage 3 A must clear the break-even probability for an eligible single. The agent must explicitly keep it and explain why.
The skill checks the offer again after a new keep. A new bookmaker, price or kickoff removes the current pick.
The review window ends after 15 minutes or at kickoff, whichever comes first. Earlier paper reviews cannot trigger a real-money recommendation.
The skill cannot place a bet. No test has established a profit. If the quoted single is unavailable, pass.

The `research` field ranks every single for research by a weighted blend of all available forecasts.
Each row gives every model's probability and edge at the quoted price, and other bookmakers' half-time prices
without their margin. The default in `src/research.json` gives each forecast the same weight, ranks by the
blend's gross edge and marks the first five games. Pass `--research FILE` or set `HALF_TIME_RESEARCH` to use
other weights, `rank_by` (`blend_edge`, `best_edge` or `spread`) or `top`. The ranking never selects a bet.
The daily scan also keeps the first model panel of every single in `daily_trial/panel/`. `--pending` lists
these games for a score check, and `--report` scores each model and the blend in `model_scores`.

The trial still measures hypothetical returns. It counts a missed review as a keep only for the paper comparison.
The second command compares the paper records. It never trains a model.

The tool keeps forecasts, reviews and final results in separate folders under `data/processed/daily_trial/`.
Preserve this local folder between sessions. A fresh checkout does not contain past reviews.
Each installation has its own paper ledger. Do not combine records from separate machines.
The records use exclusive creation and checksums. They cannot authenticate a source or prevent a person from rewriting local files.
The report measures gross hypothetical units and a separate 2% reduction in net winnings. It does not estimate execution costs.

The daily panel uses eligible Stage 3 and V4 forecasts and Premier League availability reports.
The agent checks additional team news. A single-match check can also receive confirmed starters.
The 0–0 forecasts have a different target. The player simulation lacks verified live player identifiers.
The daily panel excludes both. Only Stage 3 A determines the baseline selections.

Two additional diagnostics estimate draws at half-time. Both use local data and code.

- [MatchDashboard](https://github.com/BakerT055/BakerT-MatchDashboard/tree/6e7b4bf7f7da01844f7c61879e77a2e183779b68) supplies the method for home and away goal rates and first-half shares. We sum all tied Poisson scores.
- [futboltipster](https://github.com/Pa004/futboltipster/tree/2cc003b240ef641efe46fb63831758265b62922c) fits Dixon–Coles to first-half goals. We use its decay and target with the local solver.

See [license notices](docs/licenses/). These are adaptations. We imported no external model weights.
The daily versions use historical records before the original test cutoff in April 2022. They can miss current form and promoted teams.
The separate [blind pilot](docs/EVALUATION.md#blind-review-of-stage-3-a) uses its own earlier seasons and untouched leagues.

## One pre-match check

For a bet on one of today's fixtures, ask [half-time-check](.agents/skills/half-time-check/SKILL.md) for the daily decision on that match.
The standalone diagnostic command returns JSON. Its weighted forecast lost accuracy against direct half-time prices and cannot trigger a bet.

Run these examples from the project root. Only the first command is offline. Event availability changes.

```sh
source .venv/bin/activate && python -m src.prematch --replay 2026-02-01T14:30:00Z < .agents/skills/half-time-check/example.json
source .venv/bin/activate && python -m src.prematch --series KXEPL1H
source .venv/bin/activate && python -m src.prematch --kalshi FIRST_HALF_EVENT_TICKER
source .venv/bin/activate && python -m src.prematch --fpl FIXTURE_ID
source .venv/bin/activate && python -m src.prematch --fpl FIXTURE_ID --with-quotes < snapshot.json
```

Use a [future FPL fixture ID](https://fantasy.premierleague.com/api/fixtures/?future=1) for Premier League news. The command checks the last five completed league matches. It omits ambiguous starter histories. FPL status flags can change. Confirmed starters require a separate official source. See the skill for the optional team sheet format.

Kalshi supplies public exchange asks before fees. The observation time is the retrieval time. The tool cannot authenticate a manual quote. Supply bookmaker prices on standard input in [this format](.agents/skills/half-time-check/example.json). Omit all flags for a live manual snapshot. A quote requires home, draw and away prices for the half-time result. Full-time odds cannot replace them.

The main forecast removes the margin from direct half-time prices. A single quote has no change estimate. For E0, D1, F1, I1 and SP1, a correctly named fixture and full-time odds enable the local Stage 3 and V4 models. The optional models require the saved files. The historical blend uses the frozen Stage 3 forecasts and market controls. V4 and team news have zero decision weight. The scoreless experiments predict a different target.

Replay accepts no current feed. It uses the direct market and optional frozen Stage 3 A calculation. Stage 3 A used training dates through 2018-08-18 and validation dates through 2022-04-29. The tool excludes earlier quotes through the validation end date.

## Lineup experiment

Read the saved test with `source .venv/bin/activate && python -m src.lineup_study report`. See [the evaluation](docs/EVALUATION.md) for the comparison. The local folder is `data/processed/team_changes/run/`.

For a new checkout, restore the original Stage 3 artifacts and the price archive first. The first two commands below need public downloads if files are absent. The study refuses to replace a frozen or settled run.

```sh
source .venv/bin/activate && python -c 'from src.scoreless_data import sources; sources(fetch=True)'
source .venv/bin/activate && python -m src.team_archive
source .venv/bin/activate && python -m src.lineup_study freeze
source .venv/bin/activate && python -m src.lineup_study settle
source .venv/bin/activate && python -m src.lineup_study report
```

## Offline evidence

Read the [audit](docs/TRUTH.md) and the [comparison with three baselines](docs/EVALUATION.md).
The [candidate report](docs/STAGE3.md) separates probability accuracy from a hypothetical replay at recorded half-time prices.
The four experimental forecasts do not change the V4 predictor.

From the project root, use this command to read the saved experiment and verify its checksums.

```bash
source .venv/bin/activate && python -m src.experiments report
```

The local files under `models/experiments/` stay outside Git.
For a fresh experiment, follow the commands in the candidate report in order.
The replay needs the local 2025/26 files under `data/raw_all/*/2526.csv` to verify missing source flags.
Git excludes those files. The first two commands refuse to overwrite an existing selection or replay.
Keep the original experiment intact. Use the report command for repeat analyses.

## Independent price test

This test uses later fixtures and a different price source. The main rule estimates how the full-time draw probability changes before kickoff.
It applies the Stage 3 market calibration to that estimate. It risks one hypothetical unit if the forecast times the half-time draw price exceeds one.

The [sgodds archive](https://sgodds.com/football/data) identifies opening prices without observation times.
The main test assumes that both prices were available together.
A separate check uses timestamped Bet365 samples from [Olivier Sports Data](https://huggingface.co/oliviersportsdata).
It uses a full-time update only when it precedes the final half-time quote.
The two checks use separate competitions. Neither check proves that a bookmaker accepted a bet.

Read the saved results from the project root.

```bash
source .venv/bin/activate && python -m src.holdout report
```

The [source manifest](src/holdout_sources.json) records the original URLs and file hashes.
The test reads local copies in `models/experiments/public_asian/` and the frozen Stage 3 validation table.
The source sites can replace their downloads. A changed file fails verification.
Git excludes these inputs and the local results in `data/processed/independent/`.

For a fresh reproduction with the original inputs, run `python -m src.holdout freeze` and then `python -m src.holdout settle` in the active environment.
The first command refuses to replace an existing run. The second checks the [original decisions](docs/holdout-freeze.json) before it reads scores.
The check requires identical Parquet bytes. A different writer version can change the hash.

## Run the predictor

Use Python 3.12. Run all commands from the project root. The repository includes the V4 models and historical results.

```bash
git clone https://github.com/raulduk3/half-time-draw-predictor.git
cd half-time-draw-predictor
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In a new terminal, run `source .venv/bin/activate` again.

Run the offline demo first. It shows five example matches. The examples use the installed models and do not constitute a historical backtest.

```bash
python src/scan_v4.py --demo --show-pass
```

For one match, supply decimal full-time odds in home, draw, away order. Each value must exceed 1.

```bash
python src/predict_v4.py 'Everton' 'Man United' --league E0 --odds 3.70/3.75/1.91
```

## Update results and scan upcoming matches

The updater retrieves results from [football-data.co.uk](https://www.football-data.co.uk/). It checks each European league from its last recorded season. It fits the team and referee models again when new results arrive.

```bash
python src/update_data.py
python src/update_data.py --dry-run
python src/scan_v4.py --show-pass
python src/picks.py --min-edge 0.03 --top 5
```

The scanner excludes past dates. For matches today, it checks the kickoff against UK time when the feed supplies a time. It requires a complete set of odds from one bookmaker. The scanner returns an empty list in JSON mode if no fixtures qualify. Check stderr for download errors.

By default, the scanner shows differences of zero or more. Use `--show-pass` to include negative differences. The picks report adds recent results, league statistics and previous meetings. Its default minimum difference is 0.01.

To scan your own fixtures offline, save a CSV file as `fixtures.csv`. An optional `date` column accepts `YYYY-MM-DD` or `DD/MM/YYYY`. Without a date, the scanner uses today.

```csv
home,away,b365h,b365d,b365a,league
Everton,Man United,3.70,3.75,1.91,E0
```

```bash
python src/scan_v4.py --no-fetch --fixtures fixtures.csv --show-pass
```

## Read the output

- Model A uses logistic regression on market data. The three input odds describe the full-time result. The model estimates the probability of a half-time draw.
- Model B uses team form from the five preceding matches, league statistics, Dixon-Coles estimates, Elo ratings and referee data. The supplied model uses XGBoost.
- `inverted_edge` equals Model A minus Model B. A value of 0.03 means that the Model A estimate exceeds the Model B estimate by three percentage points.
- `market_implied` is the normalized full-time draw probability. The `b365d` field contains full-time draw odds.

The predictor uses training medians for unavailable features, such as expected goals in the bundled dataset. It excludes the fixture date from team form. The models omit injuries and lineup changes. The daily update covers 22 European leagues. The MLS and Liga MX records use full-time scores as a proxy in the team models.

The following commands write JSON to stdout and diagnostics to stderr.

```bash
python src/picks.py --json --top 3
python src/scan_v4.py --demo --show-pass --json
python src/predict_v4.py 'Everton' 'Man United' --odds 3.70/3.75/1.91 --json
```

## Get optional half-time odds

Set `ODDS_API_KEY` in your environment to use [The Odds API](https://the-odds-api.com/). Requests can consume API quota. For matched fixtures, the scanner adds half-time odds to the output. The model inputs stay the same.

```bash
python src/odds_api.py odds soccer_epl
python src/scan_v4.py --json
```

## Record results

The tracker stores records in `data/bets.json`. Use actual half-time draw odds for these records. Use the ID that the add command returns in place of `ID`.

```bash
python src/tracker.py add --home "Everton" --away "Man United" --league E0 --odds 2.40 --stake 5
python src/tracker.py result --id ID --outcome win
python src/tracker.py stats
```

## Maintain the local data

The updater stores season files in `data/raw_all/`. It writes the updated dataset and the fitted submodels to `data/processed/current/`. The supplied files stay intact.

- `python src/update_data.py --force-download` requests fresh copies of the season files.
- `python src/update_data.py --full` rebuilds local data from the bundled V2 history and the season files.
- `python src/update_data.py --skip-refit` updates the data and defers the model fits until the next normal update.

The predictor first checks for the local update. If none exists, it uses the optional V3 dataset with expected goals or the supplied V2 history.

## Test and train

Run the offline regression tests with the supplied models.

```bash
python -m unittest discover -s tests
```

Keep a copy of your models before you train. The training command replaces the files in `models/v4/`. Daily updates do not require this command.

```bash
python src/train_v4.py
```
