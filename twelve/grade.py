"""Grade finished 12 Days picks in twelve/picks.json (run after ./twelve/fetch.sh, and for NFL after ./fetch_data.sh
and python3 src/prep.py). One unit per pick at the logged price.
Pick fields: sport (nba|nhl|nfl), player, team, stat, side, line, price; NFL props also carry pid (gsis id);
NFL game lines use stat spread|total|ml with team/side/line and game_id."""
import os, sys, json
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
ROOT = os.path.join(M.HERE, '..')

def nfl_value(p):
    g = pd.read_csv(os.path.join(ROOT, 'data', 'games.csv'))
    if p['stat'] in ('spread', 'total', 'ml'):
        r = g[g.game_id == p['game_id']].iloc[0]
        if pd.isna(r.home_score):
            return None
        hs, as_ = r.home_score, r.away_score
        if p['stat'] == 'total':
            return hs + as_
        m = (hs - as_) if p['team'] == r.home_team else (as_ - hs)
        return m
    pg = pd.read_parquet(os.path.join(ROOT, 'work', 'player_games.parquet'))
    x = pg[(pg.pid == p['pid']) & (pg.game_date.astype(str).str[:10] == p['date'])]
    if p['stat'] == 'td':
        t = pd.read_parquet(os.path.join(ROOT, 'work', 'tds.parquet'))
        if x.empty:
            return 'void'
        return int(t[(t.pid == p['pid']) & (t.game_id == x.game_id.iloc[0])].tds.sum())
    if x.empty:
        return 'void'
    return float(x.iloc[0][{'rec': 'rec_yds', 'rush': 'rush_yds', 'pass': 'pass_yds', 'recs': 'rec'}[p['stat']]])

def main():
    path = os.path.join(M.HERE, 'picks.json'); P = json.load(open(path))
    nba = nhl = None
    for d in P['days']:
        p = d.get('pick')
        if not p or d.get('result') is not None:
            continue
        p['date'] = d['date']
        if p['sport'] in ('nba', 'nhl'):
            if p['sport'] == 'nba':
                nba = nba if nba is not None else M.load_nba(); df = nba
            else:
                nhl = nhl if nhl is not None else M.load_nhl(); df = nhl
            # box score dates are the local game date
            x = df[(df.team == p['team']) & (df.date == pd.Timestamp(d['date'])) &
                   (df.name.str.split().str[-1].str.lower() == p['player'].split()[-1].lower())]
            if x.empty:
                played = (df.team == p['team']) & (df.date == pd.Timestamp(d['date']))
                if played.any():
                    d['result'] = 'void'; d['units'] = 0.0      # team played, player did not: prop is void
                continue
            val = float(x.iloc[0][p['stat']])
        else:
            val = nfl_value(p)
            if val is None:
                continue
            if val == 'void':
                d['result'] = 'void'; d['units'] = 0.0; continue
        d['actual'] = val
        if p['stat'] == 'td':
            res = 'win' if val > 0 else 'loss'
        elif p['stat'] == 'ml':
            res = 'push' if val == 0 else ('win' if val > 0 else 'loss')
        elif p['stat'] == 'spread':
            res = 'push' if val + p['line'] == 0 else ('win' if val + p['line'] > 0 else 'loss')
        else:
            res = 'push' if val == p['line'] else ('win' if (val > p['line']) == (p['side'] == 'over') else 'loss')
        d['result'] = res
        d['units'] = round(M.decimal(p['price']) - 1, 3) if res == 'win' else (-1.0 if res == 'loss' else 0.0)
        print(d['day'], p['player'] if p.get('player') else p.get('label'), p['stat'], p.get('side'), p.get('line'), '->', val, res)
    json.dump(P, open(path, 'w'), indent=1)

if __name__ == '__main__':
    main()
