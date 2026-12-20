# Half-time draw predictor

If you have decided to bet on a half-time draw today, this tool helps you choose the game.
It runs every model on every priced single, blends the forecasts and gives two picks:
the best expected return at the quoted price, and the highest chance of a level half-time score.
An agent then checks team news and lineups and gives its own probability for each pick.

## What to expect

The tool cannot make a half-time draw bet profitable. It can only help you choose a less bad price.

- From 2022 to 2026, 40.7% of 28,931 matches in the test data were level at half-time.
- Bookmakers include a margin. On most days, every margin-free estimate is below the break-even probability at the quoted price.
  So the best pick usually has a small negative expected return.
- In the [evaluation](docs/EVALUATION.md) on 29,074 matches, no model beat the calibrated half-time bookmaker price.
- A blind pilot on 889 later fixtures selected 71 bets. They lost 9.93 units. The agent kept 25 of them, which lost 12.68 units.
- On 17 December 2026, the blended estimates of the five best games were one to three points below break-even.

Treat the result as the least bad choice for that day, not as a tip. Bet only an amount that you can lose.

## Install

Use Python 3.12 with pip, virtual environments and an IANA time zone database.
Run this command from the project folder.

```sh
python3.12 install.py
```

On Windows, use `py -3.12` in place of `python3.12`. Install only a copy from a trusted source. The saved models include Python pickle files.
The installer creates a private Python environment, checks the model files against their recorded hashes and runs the offline demo.
It places the command in `~/.local/bin`, the runtime in `~/.local/share/half-time-check`
and the skill in `~/.agents/skills` and `~/.claude/skills`. Use `--skills-dir PATH` for other folders and `--home PATH` for a separate installation.
The installer refuses to replace an existing installation.
To make a standalone copy, run `python3.12 install.py --build half-time.pyz`. The recipient runs `python3.12 half-time.pyz`.

## Use it

In Codex, type `$half-time-check Arsenal v Chelsea` with the teams you want.
The skill checks the match once and reports every available forecast, the price, the decision and the reasons.
It checks team sheets immediately. If a club has yet to publish its lineup, you still get the analysis.
Ask again for a fresh check. The skill schedules no follow-up.

Use `/half-time-check` in [Claude Code](https://code.claude.com/docs/en/skills) or `/skill:half-time-check` in [Pi](https://pi.dev/docs/skills).
Other agents can read [SKILL.md](.agents/skills/half-time-check/SKILL.md) and call the same command.
The command needs no account and no AI key.

```sh
half-time                          # today's games, America/Chicago date
half-time --match "Arsenal v Chelsea"  # one upcoming game on the local date
half-time --today --zone Europe/London
half-time --lineups                # only games in the next 75 minutes
half-time --demo                   # offline example with synthetic prices
```

For one match, the command accepts a unique club name or both clubs in home and away order.
It compares the blend with break-even. A positive expected return qualifies the price.
An unavailable or restricted single, or a nonpositive return, gives NO BET.
ESPN supplies starter names for some competitions. The agent checks official sources for confirmation.

The daily board prints these JSON fields.

- `best_value` and `most_likely`: the first three singles by expected return and by probability.
- `games`: every scored single, with each model's probability and expected return in `models`.
- `restricted`: offers that need multiple selections. `exchanges`: exchange asks before fees. Neither can be a pick.
- `skipped` and `errors`: games and feeds that failed.

The agent researches the games in both lists, then gives each pick with its own probability, the model blend,
the break-even probability and the expected return per unit. It never places a bet and keeps no record of bets.

## How it works

1. Prices. The tool reads free public pages from [sgodds](https://sgodds.com/football/current-odds) (Singapore Pools),
   [Nesine](https://www.nesine.com/iddaa) and [Stake Argentina](https://pba.stake.bet.ar/sports/soccer).
   It keeps one single per fixture at the highest half-time draw price, and lists the other books in `alternatives`.
   [Kalshi](https://docs.kalshi.com/api-reference/market/get-markets) and
   [Polymarket](https://docs.polymarket.com/api-reference/sports/get-valid-sports-market-types) asks appear for context only.
   A price older than 15 minutes is skipped. Retrieval time cannot prove that a bookmaker will accept a price.
2. Models. Each single gets every forecast that its inputs support:
   - `market` and `market:<book>`: the half-time prices of each bookmaker with the margin removed.
   - Stage 3 A: a frozen logistic regression on the full-time draw price of the same book.
   - For the Premier League, Bundesliga, Ligue 1, Serie A and La Liga: Stage 3 B, C and D, V4 A and B, venue Poisson
     and first-half Dixon–Coles from team history. Premier League games also get injury flags from FPL.
   - `models.notes` says which models did not run and why.
3. Blend. The probability is the weighted mean of all forecasts. All weights are equal by default.
   Pass `--research FILE` or set `HALF_TIME_RESEARCH` to use other weights from a file in the format of
   [src/research.json](src/research.json). A weight of 0 removes a model. `other_markets` sets the weight of every `market:<book>` row.
4. Picks. Expected return = probability × price − 1. Break-even = 1 / price.
5. Agent. The skill checks news and lineups and can move the blend by no more than 3 points for specific, dated facts.

Two diagnostics adapt public methods with local data: [MatchDashboard](https://github.com/BakerT055/BakerT-MatchDashboard/tree/6e7b4bf7f7da01844f7c61879e77a2e183779b68)
(home and away Poisson rates with first-half shares) and [futboltipster](https://github.com/Pa004/futboltipster/tree/2cc003b240ef641efe46fb63831758265b62922c)
(Dixon–Coles on first-half goals). See the [license notices](docs/licenses/). No external model weights are imported.
Their history ends in April 2022, so they can miss current form and promoted teams.

## One pre-match check

To choose among today's games, use [half-time-check](.agents/skills/half-time-check/SKILL.md).
The standalone diagnostic command below returns JSON for one match.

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

## Research code

The sections below describe the research behind the models. You do not need them to choose a bet.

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
