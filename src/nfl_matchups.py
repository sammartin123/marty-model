"""NFL matchup sheet: defense vs position plus each player's season against defenses like tonight's.
usage: python3 src/nfl_matchups.py slates/2026-W13.json slates/2026-W13-matchups.json  -> work/nfl_matchups_<date>.json

Needs work/player_games.parquet (src/prep.py) and out/slate.json (src/run_slate.py on the same slate file) for the
starting quarterbacks, injury statuses and the model's projections.

Defense vs position (this regular season, games before today): what each defense allowed per game to all opposing
players at QB, RB, WR and TE (positions from nflverse), ranked 1 = fewest allowed (toughest) to 32 = most (softest).
Fantasy points are PPR (no fumbles or two-point plays). The cross-check is the same rank over each defense's last 4
games. Offense vs position is the mirror image: what each offense produced per game at QB, RB, WR and TE this season,
ranked 1 = most produced. Everything on the sheet is this regular season only (Sam, Dec 7: no past years).
Player cards compare his season, last 4 games, a matchup-adjusted average (his season average scaled by how much
tonight's defense allows at his position against the league average), and this season's games against defenses in the
same third of the ranking (tough 1-11, middle 12-21, soft 22-32). Games against tonight's opponent are shown only when
they were this season.

The matchups file adds what the data cannot see: Sunday news per game, refreshed weather, extra posted lines
(with book and quote date), headline, dek and sources.
"""
import os, sys, json
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
POSL = ['QB', 'RB', 'WR', 'TE']
GRID = {'QB': ['fpts', 'pass_yds', 'pass_td', 'comp', 'rush_yds'],
        'RB': ['fpts', 'rush_yds', 'rec', 'rec_yds', 'tds'],
        'WR': ['fpts', 'rec', 'rec_yds', 'targets', 'tds'],
        'TE': ['fpts', 'rec', 'rec_yds', 'targets', 'tds']}
CARD = {'QB': ['pass_yds', 'pass_td', 'comp', 'rush_yds'],
        'RB': ['rush_yds', 'carries', 'rec', 'rec_yds', 'tds'],
        'WR': ['rec', 'rec_yds', 'targets', 'tds'],
        'TE': ['rec', 'rec_yds', 'targets', 'tds']}
LABEL = {'fpts': 'PPR pts', 'pass_yds': 'Pass yds', 'pass_td': 'Pass TD', 'comp': 'Comp', 'rush_yds': 'Rush yds',
         'carries': 'Carries', 'rec': 'Rec', 'rec_yds': 'Rec yds', 'targets': 'Targets', 'tds': 'TDs'}
STATS = list(LABEL)
# posted-line stat names (slate yard_lines and the matchups file) -> our columns
LINESTAT = {'rec': 'rec_yds', 'rush': 'rush_yds', 'pass': 'pass_yds', 'recs': 'rec', 'receptions': 'rec',
            'receiving yards': 'rec_yds', 'rushing yards': 'rush_yds', 'passing yards': 'pass_yds',
            'passing tds': 'pass_td', 'completions': 'comp', 'rush attempts': 'carries'}

def tier(r):
    return 'tough' if r <= 11 else ('middle' if r <= 21 else 'soft')

def load_pg(season, before):
    pg = pd.read_parquet(os.path.join(ROOT, 'work', 'player_games.parquet'))
    pg = pg[pg.game_date < pd.Timestamp(before)].copy()
    pg['tds'] = pg.rush_td + pg.rec_td
    pg['fpts'] = (pg.pass_yds * .04 + pg.pass_td * 4 - pg.ints * 2 + pg.rush_yds * .1 + pg.rush_td * 6
                  + pg.rec + pg.rec_yds * .1 + pg.rec_td * 6)
    # a game counts for a player when he touched the ball or took a snap
    pg = pg[(pg.snaps > 0) | (pg.carries + pg.targets + pg.pass_att > 0)]
    return pg

def dvp_table(pg, season, last_n=4):
    cur = pg[(pg.season == season) & (pg.reg == 1) & pg.pos.isin(POSL)]
    games = cur.drop_duplicates(['game_id', 'opp'])[['game_id', 'opp', 'game_date']]
    def table(x):
        s = x.groupby(['opp', 'game_id', 'pos'])[STATS].sum().unstack('pos', fill_value=0).stack('pos', future_stack=True).reset_index()
        t = s.groupby(['pos', 'opp'])[STATS].mean().reset_index().rename(columns={'pos': 'POS', 'opp': 'team'})
        for k in STATS:
            t[k + '_rank'] = t.groupby('POS')[k].rank(method='min').astype(int)
            t[k + '_lg'] = t.groupby('POS')[k].transform('mean')
        return t
    d = table(cur)
    last = games.sort_values('game_date').groupby('opp').game_id.apply(lambda s: set(s.tail(last_n)))
    rec = cur[[g in last[o] for g, o in zip(cur.game_id, cur.opp)]]
    r = table(rec).set_index(['POS', 'team'])
    for k in STATS:
        d[k + '_recent'] = [int(r.loc[(p, t), k + '_rank']) for p, t in zip(d.POS, d.team)]
    ng = games.groupby('opp').size()
    d['games'] = d.team.map(ng)
    return d

def off_table(pg, season, last_n=4):
    """Per-game production by each offense at each position this season, ranked 1 = most produced."""
    cur = pg[(pg.season == season) & (pg.reg == 1) & pg.pos.isin(POSL)]
    games = cur.drop_duplicates(['game_id', 'team'])[['game_id', 'team', 'game_date']]
    def table(x):
        s = x.groupby(['team', 'game_id', 'pos'])[STATS].sum().unstack('pos', fill_value=0).stack('pos', future_stack=True).reset_index()
        t = s.groupby(['pos', 'team'])[STATS].mean().reset_index().rename(columns={'pos': 'POS'})
        for k in STATS:
            t[k + '_rank'] = t.groupby('POS')[k].rank(method='min', ascending=False).astype(int)
            t[k + '_lg'] = t.groupby('POS')[k].transform('mean')
        return t
    d = table(cur)
    last = games.sort_values('game_date').groupby('team').game_id.apply(lambda s: set(s.tail(last_n)))
    rec = cur[[g in last[t] for g, t in zip(cur.game_id, cur.team)]]
    r = table(rec).set_index(['POS', 'team'])
    for k in STATS:
        d[k + '_recent'] = [int(r.loc[(p, t), k + '_rank']) for p, t in zip(d.POS, d.team)]
    d['games'] = d.team.map(games.groupby('team').size())
    return d

def avg(df, keys):
    if df.empty:
        return None
    return {'n': int(len(df)), **{k: round(float(df[k].mean()), 1) for k in keys}}

def am(p):
    return None if p is None else int(p)

def main(slate_path, extra_path):
    S = json.load(open(slate_path)); X = json.load(open(extra_path))
    O = json.load(open(os.path.join(ROOT, 'out', 'slate.json')))
    season, date = S['season'], S['date']
    pg = load_pg(season, date)
    D = dvp_table(pg, season); Dix = D.set_index(['POS', 'team'])
    Oix = off_table(pg, season).set_index(['POS', 'team'])
    cur = pg[(pg.season == season) & (pg.reg == 1)]
    out = {'date': date, 'label': S['label'], 'week': S['week'], 'data_through': str(cur.game_date.max().date()),
           'headline': X.get('headline', ''), 'dek': X.get('dek', ''), 'notes': X.get('notes', []),
           'sources': X.get('sources', []), 'games': []}
    for g in O['games']:
        away, home = g['meta'].get('away'), g['meta'].get('home')
        key = f'{away}_{home}'
        sg = S['games'][key]; xg = X['games'].get(key, {})
        mk = g['market']
        sh, tot = mk.get('spread_home'), mk.get('total')
        implied = None if sh is None or tot is None else {home: round((tot - sh) / 2, 1), away: round((tot + sh) / 2, 1)}
        G = {'key': key, 'away': away, 'home': home, 'title': g['meta']['title'], 'kickoff': g['meta']['kickoff'],
             'venue': g['meta']['venue'], 'roof': g['meta'].get('roof'),
             'market': {'spread_home': sh, 'total': tot, 'book': mk.get('book'), 'implied': implied},
             'qbs': g['inputs']['qbs'], 'low_conf': g['inputs'].get('low_conf', {}),
             'weather': sg.get('weather', {}), 'weather_sun': xg.get('weather'), 'wx_tag': xg.get('wx_tag'),
             'injuries': g.get('injuries', []), 'notes_sat': g['inputs'].get('notes', []), 'news': xg.get('news', []),
             'defense': {}, 'offense': {}, 'players': {}}
        for t in (away, home):
            G['defense'][t] = {p: {k: {'allowed': round(float(Dix.loc[(p, t), k]), 1), 'rank': int(Dix.loc[(p, t), k + '_rank']),
                                       'recent': int(Dix.loc[(p, t), k + '_recent']),
                                       'league': round(float(Dix.loc[(p, t), k + '_lg']), 1)} for k in STATS}
                               for p in POSL}
            G['defense'][t]['games'] = int(Dix.loc[('QB', t), 'games'])
            G['offense'][t] = {p: {k: {'made': round(float(Oix.loc[(p, t), k]), 1), 'rank': int(Oix.loc[(p, t), k + '_rank']),
                                       'recent': int(Oix.loc[(p, t), k + '_recent']),
                                       'league': round(float(Oix.loc[(p, t), k + '_lg']), 1)} for k in STATS}
                               for p in POSL}
            G['offense'][t]['games'] = int(Oix.loc[('QB', t), 'games'])
        # lines: slate yard_lines + td_odds + extra lines from the matchups file
        lines = {}
        for nm, ls in sg.get('yard_lines', {}).items():
            for l in ls:
                k = LINESTAT.get(l['stat'])
                if k:
                    lines.setdefault(nm, {})[k] = {'line': l['line'], 'side': 'over', 'price': l.get('over'), 'book': l['book']}
        for l in xg.get('lines', []):
            k = LINESTAT.get(l['stat'].lower())
            if k:
                lines.setdefault(l['player'], {})[k] = {'line': l['line'], 'side': l['side'].lower(), 'price': l.get('price'), 'book': l['book']}
        status_over = {n['player']: n['status'] for n in xg.get('status', [])}
        role = {n['player']: n['note'] for n in xg.get('role', [])}
        for t, o in ((away, home), (home, away)):
            ps = [p for p in g['players'] if p['team'] == t]
            qb = g['inputs']['qbs'].get(t)
            keep = []
            for p in ps:
                st = status_over.get(p['name'], p.get('status') or '')
                if st.lower().startswith('out'):
                    continue
                if p['is_qb']:
                    if p['name'] == qb:
                        keep.append(p)
                    continue
                share = p.get('tgt_share', 0) if p['pos'] in ('WR', 'TE') else max(p.get('car_share', 0), p.get('tgt_share', 0) * 2)
                minshare = {'RB': .2, 'WR': .12, 'TE': .1}.get(p['pos'], 1)
                if share >= minshare or p['name'] in lines or (p.get('td_mkt') and p['pos'] in ('RB', 'WR', 'TE') and share >= minshare * .6):
                    keep.append(p)
            order = {'QB': 0, 'RB': 1, 'WR': 2, 'TE': 3}
            keep.sort(key=lambda p: (order.get(p['pos'], 9), -(p.get('car_share', 0) + p.get('tgt_share', 0))))
            rows = []
            for p in keep:
                pos = p['pos'] if p['pos'] in POSL else 'WR'
                h = cur[(cur.pid == p['id'])].sort_values('game_date')
                if h.empty:
                    continue
                vs = h[h.opp == o]   # this season only
                keys = CARD[pos]
                adj = {}
                for k in keys:
                    lg = float(Dix.loc[(pos, o), k + '_lg'])
                    adj[k] = round(float(h[k].mean()) * float(Dix.loc[(pos, o), k]) / lg, 1) if lg > 0.05 else None
                sim = {}
                for k in keys:
                    rk = int(Dix.loc[(pos, o), k + '_rank']); tr = tier(rk)
                    opps = set(D[(D.POS == pos) & (D[k + '_rank'].map(tier) == tr)].team)
                    x = h[h.opp.isin(opps)]
                    sim[k] = {'tier': tr, 'n': int(len(x)), 'avg': round(float(x[k].mean()), 1) if len(x) else None,
                              'opps': sorted(set(x.opp))}
                proj = {}
                if p.get('pass'): proj['pass_yds'] = round(p['pass']['mean'], 1)
                if p.get('rush'): proj['rush_yds'] = round(p['rush']['mean'], 1)
                if p.get('rec') and pos != 'QB': proj['rec_yds'] = round(p['rec']['mean'], 1)
                if p.get('recs') and pos != 'QB': proj['rec'] = round(p['recs']['mean'], 1)
                if pos != 'QB': proj['tds'] = {'p_td': round(p['p_td'], 3), 'p_call': round(p.get('p_td_call') or p['p_td'], 3)}
                L = lines.get(p['name'], {})
                hits = {}
                for k, ln in L.items():
                    v = h[k]
                    hits[k] = {**ln, 'over': int((v > ln['line']).sum()), 'n': int(len(v)),
                               'l4_over': int((v.tail(4) > ln['line']).sum()), 'n4': int(min(4, len(v))),
                               'vs_over': int((vs[k] > ln['line']).sum()), 'vs_n': int(len(vs))}
                td = (sg.get('td_odds') or {}).get(p['name'])
                rows.append({'name': p['name'], 'id': p['id'], 'team': t, 'pos': pos,
                             'status': status_over.get(p['name'], p.get('status') or ''), 'role': role.get(p['name']),
                             'snap': round(float(h.snap_pct.tail(4).mean()) * 100) if 'snap_pct' in h else None,
                             'season': avg(h, keys), 'last4': avg(h.tail(4), keys), 'vs_opp': avg(vs, keys),
                             'vs_opp_games': [{'date': str(r['game_date'].date()), 'team': r['team'], **{k: int(r[k]) for k in keys}}
                                              for _, r in vs.iterrows()],
                             'adj': adj, 'similar': sim, 'lines': hits, 'proj': proj,
                             'td': None if not td else {'price': td['price'], 'book': td['book'], 'date': max(a[2] for a in td['all']),
                                                        'games_with_td': int((h.tds > 0).sum()), 'n': int(len(h))},
                             'opp_def': {k: {'allowed': round(float(Dix.loc[(pos, o), k]), 1), 'rank': int(Dix.loc[(pos, o), k + '_rank']),
                                             'recent': int(Dix.loc[(pos, o), k + '_recent'])} for k in keys}})
            G['players'][t] = rows
        out['games'].append(G)
    path = os.path.join(ROOT, 'work', f'nfl_matchups_{date}.json')
    json.dump(out, open(path, 'w'), indent=1)
    print('wrote', path, '| data through', out['data_through'], '|', sum(len(v) for g in out['games'] for v in g['players'].values()), 'player cards')
    return out

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
