# 12 Days of Picks

One bet a day for 12 days (Dec 2 to Dec 13, 2026) for Sam, each a separate flat-stake bet on bet365.

Page (private artifact): https://claude.ai/artifact/U8wCFSaqyr71PjFvKj3rES. Always republish `twelve/site/index.html`
to that same artifact (pass its URL).

## Rules (from Sam)

- Price 1.80 to 2.10 decimal (-125 to +110). Adjusted / alternate lines are fine if they land in that range.
- NFL on Thursday, Sunday and Monday; NBA on the other days (Sam, Dec 5: NBA and NFL only). NHL only as a fallback on a
  non-NFL day with no NBA game at all, and say so in the report.
- Allowed: game lines, player overs, player unders, Bet Builder combos. Never an under on goals, touchdowns or
  baskets (so no NBA threes-made unders, no NHL goals or points unders).
- Goal: the best chance of each pick hitting, not a parlay. All 12 in a row is about 1 in 700 even at 58% a pick.

## Daily run (noon ET)

```bash
./twelve/fetch.sh                                   # NBA and NHL box scores and schedules (sportsdataverse)
python3 twelve/grade.py                             # grade yesterday's pick
# research today's priced props and lines (named books, dated) -> twelve/days/<date>.json (copy the last one)
python3 twelve/pick.py twelve/days/<date>.json      # ranks every candidate, writes twelve/work/ranked_<date>.csv
# sanity-check the top few against injuries, minutes changes and back-to-backs, then record the pick in picks.json
python3 twelve/build_page.py                        # -> twelve/site/index.html, publish to the artifact above
```

NFL days use the main model instead: run the game or slate as in CLAUDE.md, then choose from its anytime TD,
yardage and game-line probabilities blended 40/60 with the book (`p_td_call`, `p_call_over`), keeping to the price
band. Record NFL props with the player's gsis `pid` so grade.py can grade them.

## Model and tests

`model.py` projects a player's mean from his recent games (minutes x per-minute rate for NBA, ice time x per-60
rate for NHL; half-lives tuned on 2025-26) and turns it into P(over) with a negative binomial plus a logistic
recalibration. `backtest.py` tunes on 2025-26 and tests blind on 2026-27 to date; results in `work/bt_report.json`.

Out of sample (2026-27 to Dec 1): rebounds, assists, threes and NHL shots on goal and points beat a coin flip at
lines near the projection. NBA points and PRA overs came in about 3 points less often than predicted, and NHL goals
had no skill, so `pick.py` never picks those. None of this is tested against real bet365 lines (no archive).

## Matchup sheet (added Dec 4, 2026, at Sam's request)

Instead of the model's ranking, Sam asked for the raw matchup view: each opponent's defense vs position and what
each player has averaged against that team and against defenses like it.

```bash
# save tonight's Hashtag Basketball DvP table, the Steezanomics/xEP cross-check and player positions, and the
# posted lines with book and date, in twelve/dvp/ (copy the latest files there)
python3 twelve/dvp.py <date> AWAY@HOME AWAY@HOME     # -> twelve/work/dvp_<date>.json
python3 twelve/build_dvp_page.py <date>              # -> twelve/site/matchups.html
```

Page (private artifact): https://claude.ai/artifact/HfcHTjvTAw4ChpJ62W9d7Y. Republish to that same artifact.
Rebuild it on every NBA day, in the scheduled run too.

Unattended runs cannot reach Hashtag Basketball, Steezanomics or xEP (the fetch needs a person to approve it). When no
`twelve/dvp/hashtag_<date>.csv` is saved for the night, `dvp.py` builds the defense table from our own box scores
instead: stats allowed per 48 minutes at the position this season, ranked 1-30, with ESPN's G/F/C positions (three
rows, not five), and the defense's rank over its last 10 games as the cross-check. Only `lines_<date>.json` (lines,
status, notes, sources, headline, dek) is needed then. The page says which source it used.
