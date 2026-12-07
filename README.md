# MartyMakesMoneyModel

NFL game simulator for Sam Martin. One game at a time: 100,000 simulated games, final score, anytime TD
and yardage props compared with sportsbook prices, shown on one page.

Live page (private artifact): https://claude.ai/artifact/G1Lc9453gKaZtNvn6oUVg7
Artifact slug: `79852994-f850-4c0e-876b-fdb91bc130c4`

## Run a game

```bash
pip install -r requirements.txt            # add --break-system-packages if pip asks
./fetch_data.sh                            # free nflverse data into ./data (about 150 MB)
python3 src/make_config.py PIT CIN         # AWAY HOME -> games/PIT_CIN.json (skeleton)
# fill in odds, weather and injuries in the config (see below), then:
./run_game.sh games/PIT_CIN.json           # refresh data, simulate, write site/index.html
```

Publish `site/index.html` to the artifact above (same slug, so the link never changes).

## Run a whole slate (every Sunday game)

```bash
./fetch_data.sh && python3 src/prep.py
python3 src/run_slate.py slates/2026-W10.json     # every game in the file -> out/slate.json
python3 src/build_page.py out/slate.json site/index.html
```

A slate file (`slates/<season>-W<week>.json`) lists games as `"AWAY_HOME"` keys. Teams, kickoff, venue, roof,
injuries (Out and Doubtful removed, Questionable flagged) and starting quarterbacks (current depth chart QB1,
skipping anyone ruled out) are built automatically. Each game may override `market`, `td_odds`, `yard_lines`,
`weather`, `wx_model`, `out_names`, `qb_names`, `notes` and `sources`.

The page only makes a call when all of these hold: a real sportsbook price was found, the final injury report
is in (6 PM ET two days before the game), the player is not Questionable, and neither team's quarterback is
flagged low confidence (new starter with under 60 attempts for the team, or a starter who has not practised).

## NFL matchup sheet (added Dec 6, 2026, at Sam's request)

The NFL version of the NBA matchup sheet (`twelve/README.md`). Everything is this regular season only (Sam, Dec 7:
no past years). Per game, each offense against tonight's defense position by position: what the offense produced per
game at QB, RB, WR and TE (ranked 1 = most) above what the defense allowed (ranked 1 = fewest), each with its last-4-games
rank as the cross-check, green = good for the offense in both rows. Then a card per key player with his season, last 4,
a matchup-adjusted average (season average scaled by what tonight's defense allows at his position against the league
average), his games this season against defenses ranked like today's, the model's projection, and the latest posted
line, plus weather and injury news per game. Games against tonight's opponent show only if they were this season.
Offense and defense numbers come from our own play-by-play: the free fantasy sites publish only ratings or paywall the full table.

```bash
python3 src/prep.py && python3 src/run_slate.py slates/<season>-W<week>.json   # QBs, statuses, projections -> out/slate.json
git checkout -- games ledger        # only if you are not republishing the main page: run_slate rewrites them
# slates/<season>-W<week>-matchups.json: Sunday news, status overrides, role-change notes, refreshed weather and
# wx_tag per game, extra dated lines with book, headline, dek, notes, sources (copy the latest one)
python3 src/nfl_matchups.py slates/<season>-W<week>.json slates/<season>-W<week>-matchups.json
python3 src/build_nfl_matchups.py <date>   # -> site/nfl_matchups.html
```

Page (private artifact): https://claude.ai/artifact/MYcxYPmurARUytZRjTia8V. Republish to that same artifact.
Flag any back or receiver whose role changed this week (`role` in the matchups file): his season averages come from
a different job, and the agree list sets those rows aside.

## What goes in a game config

`make_config.py` fills in teams, week, kickoff, venue, starting QBs (depth chart QB1) and the schedule's
listed spread, total and moneyline. Before running, complete these by hand or by web search:

- `market`: spread, total and moneyline from a named book. Sam prefers bet365 or Stake, then ESPN (DraftKings).
- `td_odds`: best anytime TD price per player, as `{"Player Name": {"price": 190, "book": "...", "all": [["Book", 175]]}}`.
  Names must match nflverse display names. Never invent a price: leave a player out if none is found.
- `yard_lines`: posted yardage lines, as `{"Player Name": [{"stat": "rec|rush|pass|recs", "line": 25.5, "over": -114, "book": "..."}]}`.
- `out`: gsis ids of skill players ruled out. Check Friday's final injury report. Change `qb` if a starter is out.
- `weather` and `wx_model`: use the **hourly** forecast for the kickoff window of outdoor games, not the daily
  summary. Measured effects per team from 2014 to 2025 (same team, same season):
  cold under 40F: pass yards -4%, TDs -3%; wind 15+ mph: pass yards -9%, TDs -8%; rain: pass yards -10%, TDs -14%.
  Weight the rain effect by its probability. If rain chance is 30% or more, set `precip` accordingly: the page
  then warns off receiving-yard overs (especially secondary targets) toward rushing volume, receptions or unders.
  Domes: leave `wx_model` neutral.
- `inputs.hold_players`: `{"Player Name": "reason"}` for players whose sim usage is known to be wrong (for example a
  starter back from injury while the data still splits his carries with his stand-in). Their TD calls show as Held.
- `sources`: a label and URL for every place a price or forecast came from.

## How the model works

- `src/prep.py` turns play-by-play into drive, player-game and team-game tables.
- `src/model.py`
  - Team strength: opponent-adjusted TD and field-goal rates per drive (ridge logistic, recency weighted),
    with a separate rating for each regular quarterback so a change of starter moves the numbers.
  - Game sim: possession by possession with a clock, score effects (trailing teams press) and overtime.
  - Who scores: usage shares (carries, goal-line carries, targets, air yards, red-zone and end-zone targets)
    weighted by how well each predicted TDs from 2015 to 2025, adjusted for snap-share trend, with a
    fitted boost for quarterback rushing TDs.
  - Player props use a second sim whose team scoring is anchored to the sportsbook's implied team totals
    (from the spread and total in the config). Winner, spread and total stay the model's own view.
  - Yardage: pass and rush volume tied to the simulated game script, then targets, catches and yards per player.
  - Position vs defence and head-to-head history are included at low weight. In testing neither improved accuracy.
- `src/run_game.py` runs 100,000 sims for one config and writes the JSON the page reads.
- `src/build_page.py` drops that JSON into `src/template.html`.
- `src/backtest.py` replays past games blind. `work/bt_report.json` holds the latest result, shown on the page.

## Results tracker

`src/ledger.py` snapshots every call before kickoff (`ledger/pending/`), then grades it once the game is in the
data (`ledger/graded.json`): anytime TD by whether the player scored, yardage against the line, leans against the
final score. One unit per call at the logged price. Only calls that were live before kickoff count toward the
record shown on the page. A player with no touch in the game is graded void.

## Backtest (2024, 2025 and 2026 through Week 9: 681 games)

- Winners picked: 66.5% (book favourite: 68.3%). Against the closing spread: 332-338. Totals: 339-339.
- Anytime TD probabilities are well calibrated across 16,898 player-games.
- Known soft spots: the two goal-line rushing quarterbacks (Josh Allen, Jalen Hurts) still score more often than
  the model says, and teams that have just changed quarterback score touchdowns a little less often than it says.
  The page never fades a quarterback and makes no calls on games with an unproven starter.
- No archive of past prop odds was available, so prop edges are untested against real prices.

Game-line calls are capped at Lean on the page for that reason.

## Research log

- **Projected game and box score rebuilt (Dec 3, 2026): display change, no change to any probability or call.**
  The old box score showed each player's median yards across all sims. Medians compress everyone toward the
  middle (every Chiefs receiver between 25 and 40 yards) and do not add up to the team's passing yards. Now:
  the scoring plays still come from a simulated game that lands on the projected final score (chosen for likely
  scorers, the usual passing/rushing TD mix and usual interceptions). The box score is built from the
  projections: team passing and rushing yards, completions, attempts and carries are the model's averages across
  sims that end near that score (passing blended 60/40 toward the book's QB line). Each player is placed at a
  different percentile of his own simulated range (evenly spaced low to high, handed out roughly in projected
  order with some shuffling, ranges moved 60% toward his book line), then scaled so catches sum to completions,
  receiving yards to passing yards and carries to team rushes. TD scorers use the sims where they scored that
  many times, and TD play lengths never exceed the scorer's yards. First tried picking the single sim game that
  best matched all of this at once; with only about 250 games per 100,000 landing on the exact score, no game
  met every check, so the box is built from the projections instead.
- **Calls tightened after a 26-48 start (Nov 30, 2026): call rules only, no model change.** After three graded weeks
  the record was 26-48 for -8.8 units. Yardage calls were 6-16 for -10.7 units (the model expected about +1), mostly
  against stale or placeholder-priced lines; moneyline leans 2-6 for -3.3; TD Plays and Leans 6-16 but +4.3 units
  (plus-money); spread and total leans 12-10. On 405 graded TD props the model and book were equally accurate
  (Brier 0.1549 vs 0.1554). Changes: yardage and moneyline calls stopped (logged as `shadow` for later testing),
  TD fades removed (Sam's book cannot bet them), TD Play needs a 5-point blended edge and a 15% sim (was 3 and 10%),
  and TD calls need a price quoted on game day or the day before. The thresholds were set by judgment: on the graded
  props every threshold tested left samples of under 15 bets, too few to tune on.
- **Projected game matches the predicted score (Nov 20, 2026): display change, no model change.** The projected game used
  the book-anchored prop sims, so its score could disagree with the model's predicted score and winner (MIN at SF showed
  SF 23-20 while the model had MIN 23.4-22.4). It now uses the model's own sims and lands on the predicted score rounded
  to whole points, keeping the model's favourite as the winner. Prop tables still use book-anchored team scoring.
- **Realistic projected finals (Nov 20, 2026): display change, no model change.** Rounding the average score gave finals
  like 23-22 that only happen through a missed extra point. The projected final is now the sim score (model's winner,
  every PAT made, no two-point tries) that minimises distance from the predicted score plus 1.5 x -log of how often
  that final happened in real regular-season games since 2015. MIN at SF went from 23-22 to 23-20.
- **Four upgrades (Nov 2026): tested, adopted.** Each was compared with the previous model on the same
  player-games across the 681 backtest games (`research/compare_bt.py`, bootstrap by game), and kept only
  because it measurably helped.
  1. *Props anchored to the game line* (`anchor`). Team scoring for player props is shifted to match the
     sportsbook's implied team totals; the model then only splits the yards and touchdowns. Winner, spread and
     total numbers stay the model's own view. TD log loss improved, most of all for teams with a new quarterback.
  2. *Quarterback effects* (`use_qb`, `qb_kappa`). Every regular quarterback has his own rating in the team
     strength fit, new or rarely used starters share one, and passing efficiency moves when the starter differs
     from whoever has been throwing lately. Win-probability Brier 0.221 to 0.215 (book 0.208); in games with a
     quarterback change 0.231 to 0.212. Passing-yard error in those games fell from 67 to 60 yards.
  3. *Snap counts* (`snap_gamma`). Every player with an offensive snap gets a row, and a rising or falling snap
     share nudges his usage. TD log loss improved; yardage unchanged.
  4. *Quarterback rushing TDs* (`qb_td_fix`). Quarterbacks score about 1.5 times as many rushing touchdowns as
     their carry shares imply (sneaks, scrambles). One fitted multiplier fixed most of a clear under-prediction
     (quarterbacks: predicted 10.8%, actual 16.2%; now 14.5%).
  All together against the old model on shared player-games: TD log loss 0.3958 to 0.3892, TD Brier 0.1234
  to 0.1215, pass-yard error 57.8 to 56.5 (all clearly better); receiving and rushing yardage error no clear
  difference; win-probability Brier 0.2214 to 0.2150 (book 0.2075).
- **Carries left by injured players go to the running backs (Nov 14 2026): tested, adopted** (`vacate_rb`).
  When a lead back was ruled out, his share used to be spread pro rata over everyone left, which could hand a
  quarterback 40% of the carries (Mahomes with Kenneth Walker III out). Now the vacated share goes to the
  remaining backs. Paired backtest: rushing-yard error 23.55 to 23.40 and squared error both clearly better,
  TD and every other metric no clear difference.
- **Quarterback hold is per team for player calls (Nov 16 2026).** Backtest, players at 15%+ to score: when a
  player's own team changed quarterback the model ran hot (predicted 27.7%, actual 24.0%); when only the
  opponent changed, it did not (30.3% vs 32.1%). So a low-confidence quarterback holds his own team's player
  calls and the game-line calls, and the other team's player calls stay live.
- **Thursday final report timing fixed (Nov 18 2026).** `make_config` treated a Thursday game's injury report
  as final from Tuesday evening; it now waits for Wednesday evening, like the NFL's final Thursday report.
  `inputs.hold_lines` (a reason string) holds game-line calls when the model is far from the market for a
  reason it cannot see, such as the Colts' deadline sell-off.
- **Targets left by absent players go out by recent snaps (Nov 19 2026): tested, adopted** (`vacate_tgt=1.0`).
  When receivers are traded or ruled out, their target share used to go pro rata to whoever already had the
  most targets (Tyler Warren jumped to 34% after the Colts traded Allen and Downs). Now it goes by recent snap
  share. Paired backtest: receiving-yard MAE 24.07 to 23.98, squared error and median error all clearly better,
  and better again in quarterback-change games; everything else no clear difference. Half-weight (0.5) helped
  less.
- **Yardage props vs posted lines (Nov 19 2026).** Every player with a posted line now shows it beside his
  projection with the sim's chance of clearing it. The sim's ranges are well calibrated in the backtest
  (receiving: 9.1% below the 10th percentile, 10.3% above the 90th, 48.8% over the median; rushing and passing
  similar), but with no archive of past lines the edges against real lines are untested.
- **Projected game (Nov 19 2026).** The typical-game section is now built from the prop simulations (team
  scoring set to the book's line). The box score is every player's projection across all sims: median yards,
  average volume and the chance of a TD, with the book line beside it. The final score is the most common one
  at the middle margin, and the scoring plays come from the one game out of 300,000 (`typical_batches=2`
  extra batches) that lands on that score with the usual TD/FG mix, the likeliest scorers and stat lines
  closest to the projections. The model's own view of the game is still in Model vs book.
- **Calls blend the model with the book (Nov 20 2026).** After two weeks the tracker had 87 graded priced
  props, and the book's own probabilities beat the model's (TD log loss 0.514 vs 0.534, Brier 0.172 vs 0.180;
  yardage 0.670 vs 0.822 on 17 lines). Thursday's yardage calls went 1-8, mostly overs on the Colts passing
  game that all needed the same script. From Week 11 a call uses 40% model and 60% book (`CALL_W` in
  run_game.py; the book's yardage side has the vig removed), and only the strongest call in each team's
  passing or rushing group counts (others are gated 'Correlated'). Under these rules Thursday would have had
  two live calls instead of ten. In-sample and a small sample, so revisit `CALL_W` once a few hundred props
  are graded.
- **Also tested, not adopted:** a player's own share of his team's past touchdowns as a usage feature
  (`td_hist`, no difference) and a yards-per-attempt ratio for backup quarterbacks (`qb_eff_pow`, made passing worse).
- **Coverage matchups (Nov 2026): tested, not adopted.** `research/coverage_test.py` checks whether a player's
  split against MOFC vs MOFO coverage (and man vs zone), combined with how often the opposing defence plays
  each, improves receiving predictions. Walk-forward on 2024 and 2025 (4,343 WR and TE player-games, coverage
  charting from nflverse `pbp_participation`). Result: no improvement in yards or targets for either position,
  and in the strongest predicted matchups the coverage model pointed the right way under half the time.
  Player splits barely persist year to year (correlation about 0.16, against 0.56 for overall yards per route).
  Defensive tendencies do persist, but the league-wide effect is only a few percent. Results are saved in
  `research/coverage_test_results_*.json`. Current-season coverage data is not free, so this is not worth buying.

## Call thresholds on the page

Since Nov 30, 2026 (rules live in `src/run_game.py`, `src/ledger.py` and `tdCall` / `lineCall` / `leans` in `src/template.html`):

- Anytime TD, backing a player to score only (no fades: Sam's book does not take "no touchdown" bets).
  Edge = the blended chance (40% model, 60% book) minus the price's implied chance.
  Play = edge 5+ points and sim at least 15%; Lean = edge 1.5+ points and sim at least 10%.
- A TD price only supports a call if it was quoted on game day or the day before. Give every quote its date in the
  config: `"td_odds": {"Player": {"price": 285, "book": "DraftKings", "all": [["DraftKings", 285, "2026-11-30"], ...]}}`.
  The page uses the best fresh quote; a player with only older quotes shows "Old price" and gets no call.
- Yardage props: projection only, no Play or Lean. The ledger still logs the side the model would have taken
  (`shadow`) so the lines build an archive for testing.
- Spread and total: Lean at most. Moneyline: no call (also logged as `shadow`).

Refresh the backtest a few times a season: `cd src && python3 backtest.py 2024,2025,2026 2500`.
