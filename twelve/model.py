"""12 Days of Picks: player-prop model for NBA and NHL.

For one player on one date, project the mean of a stat from his recent games (recency weighted, per minute for
NBA, per 60 minutes of ice time for NHL, times projected minutes), then turn it into P(over line) with a negative
binomial whose dispersion was fitted in backtest.py on past seasons. Data: sportsdataverse box scores
(twelve/fetch.sh). Fitted settings live in twelve/work/fit.json (written by backtest.py).
"""
import os, json, math
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
FIT = os.path.join(HERE, 'work', 'fit.json')

NBA_STATS = {'pts': 'points', 'reb': 'rebounds', 'ast': 'assists', '3pm': 'three_point_field_goals_made'}
NHL_STATS = {'sog': 'shots_on_goal', 'pts': 'points', 'ast': 'assists', 'goals': 'goals'}
DEFAULT = dict(hl_min=6.0, hl_rate=15.0, prior_w=0.5,
               k={'nba_pts': 12.0, 'nba_reb': 10.0, 'nba_ast': 8.0, 'nba_3pm': 6.0, 'nba_pra': 15.0,
                  'nhl_sog': 8.0, 'nhl_pts': 4.0, 'nhl_ast': 4.0, 'nhl_goals': 4.0})

def settings():
    s = dict(DEFAULT)
    if os.path.exists(FIT):
        s.update(json.load(open(FIT)))
    return s

# ------------------------------------------------------------------ data
def load_nba():
    fs = [os.path.join(DATA, f'nba_box_{y}.parquet') for y in (2025, 2026, 2027)]
    d = pd.concat([pd.read_parquet(f) for f in fs if os.path.exists(f)], ignore_index=True)
    d = d[(d.season_type.isin([2, 3])) & (~d.did_not_play.fillna(False)) & (d.minutes.fillna(0) > 0)].copy()
    d['date'] = pd.to_datetime(d.game_date)
    d['pid'] = d.athlete_id.astype(str); d['name'] = d.athlete_display_name; d['team'] = d.team_abbreviation
    d['min'] = d.minutes.astype(float)
    for k, c in NBA_STATS.items():
        d[k] = d[c].astype(float)
    d['pra'] = d.pts + d.reb + d.ast
    return d[['date', 'season', 'game_id', 'pid', 'name', 'team', 'min', 'starter'] + list(NBA_STATS) + ['pra']].sort_values('date')

def _toi(s):
    try:
        m, sec = str(s).split(':'); return int(m) + int(sec) / 60
    except Exception:
        return np.nan

def load_nhl():
    fs = [os.path.join(DATA, f'nhl_box_{y}.parquet') for y in (2025, 2026, 2027)]
    d = pd.concat([pd.read_parquet(f) for f in fs if os.path.exists(f)], ignore_index=True)
    d = d[d.position.isin(['C', 'L', 'R', 'D'])].copy()                    # skaters only
    d = d[d.game_id.astype(str).str[4:6].isin(['02', '03'])]               # regular season and playoffs
    d['date'] = pd.to_datetime(d.game_date)
    d['season'] = d.season.astype(int) % 10000                            # 20252026 -> 2026, same as the NBA files
    d['pid'] = d.player_id.astype(str); d['name'] = d.player_name; d['team'] = d.team_abbrev
    d['min'] = d.toi.map(_toi)
    d = d[d['min'] > 0]
    for k, c in NHL_STATS.items():
        d[k] = d[c].astype(float)
    return d[['date', 'season', 'game_id', 'pid', 'name', 'team', 'position', 'min'] + list(NHL_STATS)].sort_values('date')

# ------------------------------------------------------------------ projection
def project(hist, stat, asof, s=None, min_override=None):
    """Mean projection for one player from games strictly before `asof`. Returns (mean, minutes, n_games)."""
    s = s or settings()
    h = hist[hist.date < asof]
    if len(h) < 5:
        return None
    h = h.tail(60)
    age = np.arange(len(h))[::-1].astype(float)                       # 0 = most recent game
    prior = (h.season.values < h.season.values[-1]).astype(float)     # earlier seasons count less
    w_min = 0.5 ** (age / s['hl_min']) * np.where(prior > 0, s['prior_w'], 1.0)
    w_rate = 0.5 ** (age / s['hl_rate']) * np.where(prior > 0, s['prior_w'], 1.0)
    mins = min_override if min_override else float(np.sum(w_min * h['min']) / np.sum(w_min))
    rate = float(np.sum(w_rate * h[stat]) / np.sum(w_rate * h['min']))
    return rate * mins, mins, int(len(h))

def cal_features(mu, line, k):
    """Features for the recalibration: the raw negative-binomial logit and how far the line sits from the mean."""
    mu = np.asarray(mu, float); line = np.asarray(line, float)
    p = np.clip(stats.nbinom.sf(np.floor(line), k, k / (k + mu)), 1e-4, 1 - 1e-4)
    return np.column_stack([np.log(p / (1 - p)), (line - mu) / np.sqrt(mu + 0.5)])

def p_over(mean, line, k, cal=None):
    """P(X > line): negative binomial (variance = m + m^2/k), recalibrated with the backtest's logistic fit."""
    mean = np.maximum(np.asarray(mean, float), 0.05)
    x = cal_features(mean, line, k)
    if cal is None:
        p = 1 / (1 + np.exp(-x[:, 0]))
    else:
        p = 1 / (1 + np.exp(-(cal[0] + x @ np.array(cal[1:]))))
    return p if p.size > 1 else float(p[0])

def implied(price):
    return -price / (-price + 100) if price < 0 else 100 / (price + 100)

def decimal(price):
    return 1 + (price / 100 if price > 0 else 100 / -price)
