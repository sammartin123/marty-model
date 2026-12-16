"""Tonight's NBA matchup sheet: defense vs position plus each player's history against that defense.
usage: python3 twelve/dvp.py 2026-12-04 PHI@ATL SA@DAL   -> twelve/work/dvp_<date>.json

Inputs, all saved in twelve/dvp/ so a night can be rebuilt:
  hashtag_<date>.csv     Hashtag Basketball defense vs position (PG/SG/SF/PF/C, whole season, per 48 minutes at the
                         position). Its own ranks run 1-150 across every row, so ranks here are recomputed within each
                         position: 1 = fewest allowed (toughest), 30 = most allowed (softest).
  crosscheck_<date>.json Steezanomics and xEP ranks for tonight's teams (sites assign positions differently, so they
                         disagree; agreement means more), and the positions used for tonight's players.
  lines_<date>.json      tonight's posted lines, for reference only (book and date on each).
Box scores (twelve/data, ESPN via sportsdataverse) give each player's season and last-10 averages, every game against
tonight's opponent since 2024-25, and this season's games against defenses in the same third of the ranking at his
position (tough 1-10, middle 11-20, soft 21-30) for each stat.
"""
import os, sys, json
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STATS = {'pts': ('points', 'PTS'), 'reb': ('rebounds', 'REB'), 'ast': ('assists', 'AST'), 'fg3': ('three_point_field_goals_made', '3PM')}
H2E = {'PHO': 'PHX', 'UTA': 'UTAH', 'WAS': 'WSH'}           # Hashtag -> ESPN abbreviations
NBA = {'ATL','BOS','BKN','CHA','CHI','CLE','DAL','DEN','DET','GS','HOU','IND','LAC','LAL','MEM','MIA','MIL','MIN',
       'NO','NY','OKC','ORL','PHI','PHX','POR','SAC','SA','TOR','UTAH','WSH'}

def load_box():
    fs = [os.path.join(HERE, 'data', f'nba_box_{y}.parquet') for y in (2025, 2026, 2027)]
    b = pd.concat([pd.read_parquet(f) for f in fs if os.path.exists(f)], ignore_index=True)
    b = b[b.season_type.isin([2, 3]) & (b.minutes.fillna(0) > 0)]
    b = b[b.team_abbreviation.isin(NBA) & b.opponent_team_abbreviation.isin(NBA)].copy()
    b['date'] = pd.to_datetime(b.game_date); b['min'] = b.minutes.astype(float)
    for k, (c, _) in STATS.items():
        b[k] = b[c].astype(float)
    b['pid'] = b.athlete_id.astype(str); b['name'] = b.athlete_display_name
    b['team'] = b.team_abbreviation; b['opp'] = b.opponent_team_abbreviation
    b['epos'] = b.athlete_position_abbreviation.fillna('')
    return b[['season', 'season_type', 'game_id', 'date', 'pid', 'name', 'team', 'opp', 'min', 'starter', 'epos'] + list(STATS)]

def box_dvp(b, recent_n=10):
    """Defense vs position from our own box scores (used when no Hashtag file is saved for the night, e.g. unattended
    runs). ESPN tags players G, F or C only. For each defense and position: stats allowed per 48 minutes played by
    opponents at that position (like Hashtag's per-48-at-position), this regular season; ranked 1 = fewest allowed.
    'recent' is the same rank over each defense's last `recent_n` games, shown as the cross-check."""
    cur = b[(b.season == b.season.max()) & (b.season_type == 2) & b.epos.isin(['G', 'F', 'C'])]
    def table(x):
        g = x.groupby(['epos', 'opp'])[['min'] + list(STATS)].sum()
        for k in STATS:
            g[k] = (g[k] / g['min'] * 48).round(1)
        g = g.reset_index().rename(columns={'epos': 'POS', 'opp': 'team'})
        for k in STATS:
            g[k + '_rank'] = g.groupby('POS')[k].rank(method='min').astype(int)
            g[k + '_lg'] = g.groupby('POS')[k].transform('mean')
        return g
    d = table(cur)
    last = cur.drop_duplicates(['game_id', 'opp']).sort_values('date').groupby('opp').game_id.apply(lambda s: set(s.tail(recent_n)))
    rec = cur[[gid in last[o] for gid, o in zip(cur.game_id, cur.opp)]]
    r = table(rec).set_index(['POS', 'team'])
    for k in STATS:
        d[k + '_recent'] = [int(r.loc[(p, t), k + '_rank']) for p, t in zip(d.POS, d.team)]
    return d

def load_dvp(date):
    d = pd.read_csv(os.path.join(HERE, 'dvp', f'hashtag_{date}.csv'))
    d['team'] = d.TEAM.replace(H2E)
    for k, (_, col) in STATS.items():
        d[k] = d[col]
        d[k + '_rank'] = d.groupby('POS')[col].rank(method='min').astype(int)
        d[k + '_lg'] = d.groupby('POS')[col].transform('mean')
    return d

def tier(r):
    return 'tough' if r <= 10 else ('middle' if r <= 20 else 'soft')

def avg(df):
    if df.empty:
        return None
    return {'n': int(len(df)), 'min': round(df['min'].mean(), 1), **{k: round(df[k].mean(), 1) for k in STATS}}

def main(date, matchups, min_mpg=15.0):
    b = load_box()
    own = not os.path.exists(os.path.join(HERE, 'dvp', f'hashtag_{date}.csv'))
    D = box_dvp(b) if own else load_dvp(date)
    POSL = ('G', 'F', 'C') if own else ('PG', 'SG', 'SF', 'PF', 'C')
    X = {} if own else json.load(open(os.path.join(HERE, 'dvp', f'crosscheck_{date}.json')))
    L = json.load(open(os.path.join(HERE, 'dvp', f'lines_{date}.json')))
    status = L.get('status', {})
    cur_season = int(b.season.max())
    cur = b[(b.season == cur_season) & (b.season_type == 2)]
    Dix = D.set_index(['POS', 'team'])
    now_team = cur.sort_values('date').groupby('pid').team.last()   # traded players belong to their new team only
    out = {'date': date, 'box_through': str(cur.date.max().date()), 'games': [], 'notes': L.get('notes', []),
           'positions': list(POSL), 'dvp_source': 'box' if own else 'hashtag',
           'headline': L.get('headline', ''), 'dek': L.get('dek', ''),
           'sources': L.get('sources', [])}
    for m in matchups:
        away, home = m.split('@')
        g = {'away': away, 'home': home, 'kick': L['games'].get(m, ''), 'defense': {}, 'players': {}}
        for t in (away, home):
            g['defense'][t] = {}
            for pos in POSL:
                r = Dix.loc[(pos, t)]
                g['defense'][t][pos] = {k: {'allowed': float(r[k]), 'rank': int(r[k + '_rank']), 'league': round(float(r[k + '_lg']), 1),
                                            'steez': int(r[k + '_recent']) if own else X['steez'][pos][t][i]} for i, k in enumerate(STATS)}
                g['defense'][t][pos]['xep_pts'] = None if own else X['xep_pts'][pos][t]
        for t, o in ((away, home), (home, away)):
            tg = cur[cur.team == t]
            last5 = tg.drop_duplicates('game_id').sort_values('date').game_id.tail(5)
            recent = set(tg[tg.game_id.isin(last5)].pid)
            rows = []
            for pid, h in tg.groupby('pid'):
                h = cur[cur.pid == pid].sort_values('date'); name = h.name.iloc[-1]   # whole season, incl. games for a former team
                st = status.get(name, '')
                if (pid not in recent and not st) or h['min'].mean() < min_mpg:
                    continue
                if st.lower().startswith('out') or now_team.get(pid) != t:
                    continue
                pos_raw = h.epos.iloc[-1] if own else X['positions'].get(name)
                if not pos_raw:
                    continue
                pos = pos_raw.rstrip('*')
                allg = b[b.pid == pid].sort_values('date')
                vs = allg[allg.opp == o]
                sim = {}
                for k in STATS:
                    rk = int(Dix.loc[(pos, o), k + '_rank']); tr = tier(rk)
                    opps = set(D[(D.POS == pos) & (D[k + '_rank'].map(tier) == tr)].team)
                    x = h[h.opp.isin(opps)]
                    sim[k] = {'tier': tr, 'n': int(len(x)), 'avg': round(x[k].mean(), 1) if len(x) else None,
                              'opps': sorted(set(x.opp))}
                lines = L['lines'].get(name, {})
                hits = {}
                for k, ln in lines.items():
                    v = h[k]; hits[k] = {'line': ln['line'], 'book': ln['book'], 'o': ln.get('o'), 'u': ln.get('u'), 'over': int((v > ln['line']).sum()), 'n': int(len(v)),
                                         'last10_over': int((v.tail(10) > ln['line']).sum()), 'n10': int(min(10, len(v))),
                                         'sim_over': int((h[h.opp.isin(set(sim[k]['opps']))][k] > ln['line']).sum()), 'sim_n': sim[k]['n'],
                                         'vs_over': int((vs[k] > ln['line']).sum()), 'vs_n': int(len(vs))}
                rows.append({'name': name, 'team': t, 'pos': pos_raw, 'status': st,
                             'season': avg(h), 'last10': avg(h.tail(10)), 'vs_opp': avg(vs),
                             'vs_opp_games': [{'date': str(r['date'].date()), 'team': r['team'], 'min': int(r['min']),
                                               **{k: int(r[k]) for k in STATS}} for _, r in vs.iterrows()],
                             'similar': sim, 'lines': hits,
                             'opp_def': {k: {'allowed': float(Dix.loc[(pos, o), k]), 'rank': int(Dix.loc[(pos, o), k + '_rank'])} for k in STATS}})
            rows.sort(key=lambda r: -r['season']['min'])
            g['players'][t] = rows
        out['games'].append(g)
    os.makedirs(os.path.join(HERE, 'work'), exist_ok=True)
    path = os.path.join(HERE, 'work', f'dvp_{date}.json')
    json.dump(out, open(path, 'w'), indent=1)
    print('wrote', path, '| box scores through', out['box_through'])
    return out

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
