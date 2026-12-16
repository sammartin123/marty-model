"""Build the Tonight's Matchups page from twelve/work/dvp_<date>.json (made by twelve/dvp.py).
usage: python3 twelve/build_dvp_page.py 2026-12-04   -> twelve/site/matchups.html
"""
import os, sys, json, html
from datetime import date as _d

HERE = os.path.dirname(os.path.abspath(__file__))
STAT = [('pts', 'Points'), ('reb', 'Rebounds'), ('ast', 'Assists'), ('fg3', 'Threes')]
SHORT = {'pts': 'PTS', 'reb': 'REB', 'ast': 'AST', 'fg3': '3PM'}
POS = ['PG', 'SG', 'SF', 'PF', 'C']
NAMES = {'ATL': 'Hawks', 'PHI': '76ers', 'SA': 'Spurs', 'DAL': 'Mavericks', 'BOS': 'Celtics', 'DET': 'Pistons', 'MEM': 'Grizzlies', 'POR': 'Trail Blazers', 'MIL': 'Bucks', 'CHA': 'Hornets', 'WSH': 'Wizards', 'ORL': 'Magic', 'GS': 'Warriors', 'CLE': 'Cavaliers', 'NY': 'Knicks', 'MIA': 'Heat', 'MIN': 'Timberwolves', 'PHX': 'Suns', 'DEN': 'Nuggets', 'UTAH': 'Jazz', 'LAL': 'Lakers', 'HOU': 'Rockets', 'CHI': 'Bulls', 'NO': 'Pelicans', 'SAC': 'Kings', 'OKC': 'Thunder', 'BKN': 'Nets', 'TOR': 'Raptors', 'LAC': 'Clippers', 'IND': 'Pacers'}
e = lambda s: html.escape(str(s))
GRIDHOW = {
 'hashtag': "Each cell is what that defense allows per game to players at the position (Hashtag Basketball, whole season, per 48 minutes at the position), with its rank from #1 (allows the least) to #30. The small numbers are the same rank on Steezanomics, and for points also xEP. A tick means every site puts the team in the same third.",
 'box': "Each cell is what that defense has allowed this season to opponents at the position, per 48 minutes played at that position, worked out from every box score (ESPN tags players only as guard, forward or centre), with its rank from #1 (allows the least) to #30. The small number is the same rank over the defense's last 10 games; a tick means the season and recent ranks fall in the same third, so the matchup is not just an early-season leftover."}

def am(p):
    return '' if p is None else (f'+{p}' if p > 0 else str(p))

def in_band(p):
    return p is not None and (-125 <= p <= -100 or 100 <= p <= 110)

def heat(rank):
    # 1 = fewest allowed (tough, red) ... 30 = most allowed (soft, green)
    t = (rank - 1) / 29
    stops = [(0x9e, 0x1f, 0x2b), (0x3a, 0x26, 0x28), (0x1f, 0x7a, 0x52)]   # tough red, neutral, soft green
    a, b, u = (stops[0], stops[1], t * 2) if t < .5 else (stops[1], stops[2], (t - .5) * 2)
    return '#' + ''.join(f'{round(x + (y - x) * u):02x}' for x, y in zip(a, b))

def tier_word(r):
    return 'tough' if r <= 10 else ('mid' if r <= 20 else 'soft')

def agrees(ranks):
    ts = {tier_word(r) for r in ranks}
    return len(ts) == 1

def defense_grid(team, opp, d, POS=POS):
    rows = []
    for pos in POS:
        cells = []
        for k, _ in STAT:
            c = d[pos][k]
            others = [c['steez']] + ([d[pos]['xep_pts']] if k == 'pts' and d[pos].get('xep_pts') is not None else [])
            ok = agrees([c['rank']] + others)
            oth = ' · '.join(f'#{r}' for r in others)
            cells.append(f"<td style='background:{heat(c['rank'])}' title='League average {c['league']}'>"
                         f"<b>{c['allowed']:.1f}</b><span>#{c['rank']}</span><small class='{'ag' if ok else ''}'>{'✓ ' if ok else ''}{oth}</small></td>")
        rows.append(f"<tr><th>{pos}</th>{''.join(cells)}</tr>")
    return (f"<div class='dv'><h3>{e(NAMES.get(team, team))} defense <span>faced by the {e(NAMES.get(opp, opp))}</span></h3>"
            f"<div class='scroll'><table class='heat'><thead><tr><th></th>{''.join(f'<th>{SHORT[k]}</th>' for k, _ in STAT)}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div></div>")

def agreements(O):
    out = []
    for g in O['games']:
        for t, ps in g['players'].items():
            for p in ps:
                for k, h in p['lines'].items():
                    ln = h['line']; vals = [('season', p['season'][k]), ('last 10', p['last10'][k])]
                    if p['vs_opp'] and p['vs_opp']['n'] >= 3:
                        vals.append(('vs opp', p['vs_opp'][k]))
                    if p['similar'][k]['n'] >= 3:
                        vals.append(('similar D', p['similar'][k]['avg']))
                    if len(vals) < 4:
                        continue
                    side = 'over' if all(v > ln for _, v in vals) else ('under' if all(v < ln for _, v in vals) else None)
                    if not side:
                        continue
                    price = h['o'] if side == 'over' else h['u']
                    cnt = h['over'] if side == 'over' else h['n'] - h['over']
                    rule = 'Not allowed (threes under)' if (side == 'under' and k == 'fg3') else ('In the -125 to +110 band' if in_band(price) else ('No price found' if price is None else 'Outside the price band'))
                    out.append(dict(p=p, k=k, side=side, line=ln, price=price, book=h['book'], vals=vals, cnt=cnt, n=h['n'], rule=rule,
                                    od=p['opp_def'][k]['rank'], ok=in_band(price) and not (side == 'under' and k == 'fg3')))
    out.sort(key=lambda r: (not r['ok'], -abs(sum(v for _, v in r['vals']) / len(r['vals']) - r['line']) / max(r['line'], 1)))
    return out

def agree_rows(A):
    rows = []
    for r in A:
        p = r['p']
        vals = ' / '.join(f"{v:.1f}" for _, v in r['vals'])
        rows.append(f"<tr class='{'' if r['ok'] else 'dim'}'><td><b>{e(p['name'])}</b> <span class='mut'>{e(p['team'])} {e(p['pos'])}</span></td>"
                    f"<td>{r['side']} {r['line']} {SHORT[r['k']]}</td><td class='n'>{am(r['price']) or '–'}<br><span class='mut'>{e(r['book'].split(' (')[0])}</span></td>"
                    f"<td class='n'>{vals}</td><td class='n'>{r['cnt']} of {r['n']}</td><td class='n'>#{r['od']}</td><td>{e(r['rule'])}</td></tr>")
    return ''.join(rows)

def fmt(a, k):
    return '–' if not a or a.get(k) is None else f"{a[k]:.1f}"

def player_card(p, opp):
    rows = []
    for k, lab in STAT:
        od = p['opp_def'][k]; sim = p['similar'][k]; h = p['lines'].get(k)
        vs = p['vs_opp']
        sv = '–' if sim['avg'] is None else f"{sim['avg']:.1f}"
        line = '–'
        if h:
            pr = ' '.join(x for x in [f"o{am(h['o'])}" if h['o'] is not None else '', f"u{am(h['u'])}" if h['u'] is not None else ''] if x)
            line = f"<b>{h['line']}</b><br><span class='mut'>{pr} {e(h['book'].split(' (')[0])}</span><br><span class='mut'>{h['over']}/{h['n']} over</span>"
        rows.append(f"<tr><th>{SHORT[k]}</th><td class='n' style='background:{heat(od['rank'])}'>#{od['rank']}</td>"
                    f"<td class='n'>{fmt(p['season'], k)}</td><td class='n'>{fmt(p['last10'], k)}</td>"
                    f"<td class='n'>{fmt(vs, k)}</td>"
                    f"<td class='n'>{sv}<br><span class='mut'>{sim['tier']}, {sim['n']}g</span></td>"
                    f"<td class='n ln'>{line}</td></tr>")
    log = ''
    if p['vs_opp_games']:
        lr = ''.join(f"<tr><td>{g['date']}</td><td>{e(g['team'])}</td><td class='n'>{g['min']}</td><td class='n'>{g['pts']}</td><td class='n'>{g['reb']}</td><td class='n'>{g['ast']}</td><td class='n'>{g['fg3']}</td></tr>" for g in reversed(p['vs_opp_games']))
        log = (f"<details><summary>Every game against {e(opp)} since 2024-25 ({len(p['vs_opp_games'])})</summary><div class='scroll'><table class='log'>"
               f"<thead><tr><th>Date</th><th>For</th><th>Min</th><th>PTS</th><th>REB</th><th>AST</th><th>3PM</th></tr></thead><tbody>{lr}</tbody></table></div></details>")
    st = f"<p class='st'>{e(p['status'])}</p>" if p['status'] else ''
    return (f"<article class='card'><header><h4>{e(p['name'])}</h4><span>{e(p['pos'])} · {p['season']['min']:.0f} min · {p['season']['n']} games</span></header>{st}"
            f"<div class='scroll'><table class='pl'><thead><tr><th></th><th>Opp D</th><th>Szn</th><th>L10</th><th>vs {e(opp)}{'' if not p['vs_opp'] else ' (' + str(p['vs_opp']['n']) + ')'}</th><th>Sim D</th><th>Line</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>{log}</article>")

def main(date):
    O = json.load(open(os.path.join(HERE, 'work', f'dvp_{date}.json')))
    dt = _d.fromisoformat(date); day = dt.strftime('%A, %B ') + str(dt.day)
    A = agreements(O)
    games = []
    for g in O['games']:
        a, h = g['away'], g['home']
        P = O.get('positions', POS)
        grids = defense_grid(h, a, g['defense'][h], P) + defense_grid(a, h, g['defense'][a], P)
        teams = ''
        for t, o in ((a, h), (h, a)):
            cards = ''.join(player_card(p, o) for p in g['players'][t])
            teams += f"<h3 class='tm'>{e(NAMES.get(t, t))} players <span>against the {e(NAMES.get(o, o))} defense</span></h3><div class='cards'>{cards}</div>"
        games.append(f"<section class='band game'><div class='in'><h2>{e(g['kick'])}</h2><div class='grids'>{grids}</div>{teams}</div></section>")
    notes = ''.join(f'<li>{e(n)}</li>' for n in O['notes'])
    srcs = ''.join(f"<li><a href='{e(s['url'])}' target='_blank' rel='noopener'>{e(s['label'])}</a></li>" for s in O['sources'])
    tpl = open(os.path.join(HERE, 'matchups_template.html')).read()
    out = (tpl.replace('{{DAY}}', e(day)).replace('{{THROUGH}}', e(_d.fromisoformat(O['box_through']).strftime('%b ') + str(_d.fromisoformat(O['box_through']).day)))
           .replace('{{HEADLINE}}', e(O['headline'])).replace('{{DEK}}', e(O['dek']))
           .replace('{{AGREE}}', agree_rows(A)).replace('{{GAMES}}', ''.join(games))
           .replace('{{GRIDHOW}}', e(GRIDHOW[O.get('dvp_source', 'hashtag')])).replace('{{NOTES}}', notes).replace('{{SOURCES}}', srcs))
    os.makedirs(os.path.join(HERE, 'site'), exist_ok=True)
    path = os.path.join(HERE, 'site', 'matchups.html')
    open(path, 'w').write(out)
    print('wrote', path, '|', len(A), 'lines where every split agrees')

if __name__ == '__main__':
    main(sys.argv[1])
