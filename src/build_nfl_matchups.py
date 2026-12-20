"""Build the NFL Matchups page from work/nfl_matchups_<date>.json (made by src/nfl_matchups.py).
usage: python3 src/build_nfl_matchups.py 2026-12-06   -> site/nfl_matchups.html
"""
import os, sys, json, html
from datetime import date as _d

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nfl_matchups import GRID, CARD, LABEL, POSL
e = lambda s: html.escape(str(s))

def am(p):
    return '' if p is None else (f'+{p}' if p > 0 else str(p))

def in_band(p):
    return p is not None and (-125 <= p <= -100 or 100 <= p <= 110)

def heat(rank, n=32):
    t = (rank - 1) / (n - 1)
    stops = [(0x9e, 0x1f, 0x2b), (0x3a, 0x26, 0x28), (0x1f, 0x7a, 0x52)]
    a, b, u = (stops[0], stops[1], t * 2) if t < .5 else (stops[1], stops[2], (t - .5) * 2)
    return '#' + ''.join(f'{round(x + (y - x) * u):02x}' for x, y in zip(a, b))

def third(r):
    return 0 if r <= 11 else (1 if r <= 21 else 2)

def fmt(v, k):
    if v is None:
        return '–'
    return f'{v:.1f}' if k not in ('pass_yds', 'rush_yds', 'rec_yds') else f'{v:.0f}' if v >= 100 else f'{v:.1f}'

def wx_tag(g):
    """Badge for the game index: set per game in the matchups file (wx_tag), else read from the slate weather."""
    t = g.get('wx_tag')
    if not t:
        w = g['weather']; summ = (w.get('summary') or '').lower()
        t = ('Indoors' if 'indoor' in summ or 'dome' in summ else 'Snow' if 'snow' in summ else
             'Rain' if (w.get('precip') or 0) >= 30 else 'Roof' if 'roof' in summ else 'Dry')
    cls = {'Indoors': 'in', 'Roof': 'in', 'Snow': 'snow', 'Rain': 'wet', 'Storms': 'wet'}.get(t, 'dry')
    return f"<span class='wx {cls}'>{e(t)}</span>"

def matchup_grid(off_t, def_t, off, dfn, names):
    """This season's offense against this season's defense, position by position. Two rows per position: what the
    offense produces per game (rank 1 = most) and what the defense allows (rank 1 = fewest). Green = good for the
    offense in both rows, red = good for the defense."""
    rows = []
    for pos in POSL:
        for side, d in (('O', off), ('D', dfn)):
            cells = []
            for k in GRID[pos]:
                c = d[pos][k]
                v = c['made'] if side == 'O' else c['allowed']
                col = heat(33 - c['rank']) if side == 'O' else heat(c['rank'])
                ok = third(c['rank']) == third(c['recent'])
                cells.append(f"<td style='background:{col}' title='League average {c['league']}'><em>{LABEL[k]}</em>"
                             f"<b>{v:.1f}</b><span>#{c['rank']}</span><small class='{'ag' if ok else ''}'>{'✓ ' if ok else ''}L4 #{c['recent']}</small></td>")
            who = f"{off_t} offense" if side == 'O' else f"{def_t} defense"
            head = f"<th rowspan='2'>{pos}</th>" if side == 'O' else ''
            rows.append(f"<tr class='{'mo' if side == 'O' else 'md'}'>{head}<td class='who'>{e(who)}</td>{''.join(cells)}</tr>")
    return (f"<div class='dv'><h3>{e(names[off_t])} offense vs {e(names[def_t])} defense "
            f"<span>this season · {off['games']} and {dfn['games']} games</span></h3>"
            f"<div class='scroll'><table class='heat mu'><tbody>{''.join(rows)}</tbody></table></div></div>")

def agreements(O):
    out = []
    for g in O['games']:
        for t, ps in g['players'].items():
            for p in ps:
                for k, h in p['lines'].items():
                    ln = h['line']
                    if k not in p['similar'] or p['similar'][k]['n'] < 3 or p['adj'].get(k) is None:   # e.g. a WR's rushing line: not on his card
                        continue
                    vals = [('season', p['season'][k]), ('last 4', p['last4'][k]), ('adjusted', p['adj'][k]),
                            ('similar D', p['similar'][k]['avg'])]
                    side = 'over' if all(v > ln for _, v in vals) else ('under' if all(v < ln for _, v in vals) else None)
                    if not side:
                        continue
                    price = h['price'] if h['side'] == side else None
                    cnt = h['over'] if side == 'over' else h['n'] - h['over']
                    out.append(dict(p=p, k=k, side=side, line=ln, price=price, book=h['book'], vals=vals, cnt=cnt, n=h['n'],
                                    od=p['opp_def'][k]['rank'], ok=price is not None and 'not named' not in h['book'] and not p.get('role')))
    out.sort(key=lambda r: (not r['ok'], -abs(sum(v for _, v in r['vals']) / len(r['vals']) - r['line']) / max(r['line'], 1)))
    return out

def agree_rows(A):
    rows = []
    for r in A:
        p = r['p']; vals = ' / '.join(fmt(v, r['k']) for _, v in r['vals'])
        band = " <span class='tag'>· in the 12 Days band</span>" if in_band(r['price']) else ''
        flag = f"<br><span class='role'>Role change: averages understate today's job</span>" if p.get('role') and p['role'].startswith('Role') else (f"<br><span class='role'>{e(p['role'])}</span>" if p.get('role') else '')
        rows.append(f"<tr class='{'' if r['ok'] else 'dim'}'><td><b>{e(p['name'])}</b> <span class='mut'>{e(p['team'])} {e(p['pos'])}</span>{flag}</td>"
                    f"<td>{r['side']} {r['line']} {LABEL[r['k']].lower()}</td><td class='n'>{am(r['price']) or '–'}</td>"
                    f"<td class='n'>{vals}</td><td class='n'>{r['cnt']} of {r['n']}</td><td class='n'>#{r['od']}</td><td>{e(r['book'])}{band}</td></tr>")
    return ''.join(rows) or "<tr><td colspan='7' class='mut'>No posted line has every split on the same side today.</td></tr>"

def player_card(p, opp):
    rows = []
    for k in CARD[p['pos']]:
        od = p['opp_def'][k]; sim = p['similar'][k]; h = p['lines'].get(k)
        sv = '–' if sim['avg'] is None else fmt(sim['avg'], k)
        model = '–'
        if k == 'tds' and p['proj'].get('tds'):
            model = f"{p['proj']['tds']['p_td'] * 100:.0f}%"
        elif p['proj'].get(k) is not None:
            model = fmt(p['proj'][k], k)
        line = '–'
        if h:
            pr = f"{h['side'][0]}{am(h['price'])}" if h.get('price') is not None else h['side']
            line = (f"<b>{h['line']}</b><br><span class='mut'>{pr} · {e(h['book'])}</span>"
                    f"<br><span class='mut'>{h['over']}/{h['n']} over</span>")
        if k == 'tds' and p.get('td'):
            t = p['td']
            line = (f"<b>TD {am(t['price'])}</b><br><span class='mut'>{e(t['book'])} ({t['date'][5:].replace('-', '/')})</span>"
                    f"<br><span class='mut'>scored in {t['games_with_td']}/{t['n']}</span>")
        rows.append(f"<tr><th>{LABEL[k]}</th><td class='n' style='background:{heat(od['rank'])}'>#{od['rank']}</td>"
                    f"<td class='n'>{fmt(p['season'][k], k)}</td><td class='n'>{fmt(p['last4'][k], k)}</td>"
                    f"<td class='n'>{fmt(p['adj'].get(k), k)}</td>"
                    f"<td class='n'>{sv}<br><span class='mut'>{sim['tier']}, {sim['n']}g</span></td>"
                    f"<td class='n'>{model}</td><td class='n ln'>{line}</td></tr>")
    log = ''
    if p['vs_opp_games']:
        ks = CARD[p['pos']]
        lr = ''.join(f"<tr><td>{g['date']}</td><td>{e(g['team'])}</td>{''.join(f'<td class=n>{g[k]}</td>' for k in ks)}</tr>" for g in reversed(p['vs_opp_games']))
        log = (f"<details><summary>Earlier this season against {e(opp)} ({len(p['vs_opp_games'])})</summary><div class='scroll'><table class='log'>"
               f"<thead><tr><th>Date</th><th>For</th>{''.join(f'<th>{LABEL[k]}</th>' for k in ks)}</tr></thead><tbody>{lr}</tbody></table></div></details>")
    st = (f"<p class='st'>{e(p['status'])}</p>" if p['status'] else '') + (f"<p class='role'>{e(p['role'])}</p>" if p.get('role') else '')
    snap = f" · {p['snap']}% snaps L4" if p.get('snap') is not None else ''
    return (f"<article class='card'><header><h4>{e(p['name'])}</h4><span>{e(p['pos'])} · {p['season']['n']} games{snap}</span></header>{st}"
            f"<div class='scroll'><table class='pl'><thead><tr><th></th><th>Opp D</th><th>Szn</th><th>L4</th><th>Adj</th><th>Sim D</th><th>Model</th><th>Line</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>{log}</article>")

def conditions(g, names):
    w = g['weather']; a, h = g['away'], g['home']
    wl = [f"<li><b>{e(w.get('summary', ''))}</b>{(' · ' + e(w['note'])) if w.get('note') and w.get('precip') is None else ''}</li>"]
    if g.get('weather_sun'):
        wl.append(f"<li class='sun'>{e(g['weather_sun'])}</li>")
    if w.get('effect'):
        wl.append(f"<li>{e(w['effect'])}</li>")
    qbs = ' vs '.join(f"{e(g['qbs'][t])} ({t})" for t in (a, h))
    news = ''.join(f"<li class='sun'>{e(n)}</li>" for n in g['news'])
    sat = ''.join(f"<li>{e(n)}</li>" for n in g['notes_sat'])
    inj = ''.join(f"<li>{e(i)}</li>" for i in g['injuries'])
    return (f"<div class='cond'><div class='box'><h3>Weather</h3><ul>{''.join(wl)}</ul></div>"
            f"<div class='box'><h3>Quarterbacks and news</h3><ul><li><b>{qbs}</b></li>{news}{sat}</ul>"
            f"{'<details><summary>Official injury designations</summary><ul>' + inj + '</ul></details>' if inj else ''}</div></div>")

def main(date):
    O = json.load(open(os.path.join(ROOT, 'work', f'nfl_matchups_{date}.json')))
    S = json.load(open(os.path.join(ROOT, 'out', 'slate.json')))
    names = {}
    for g in S['games']:
        names[g['meta']['away']] = g['meta']['away_name']; names[g['meta']['home']] = g['meta']['home_name']
    A = agreements(O)
    games, idx = [], []
    for g in O['games']:
        a, h = g['away'], g['home']; m = g['market']
        fav = None
        if m['spread_home'] is not None:
            sh = m['spread_home']
            fav = f"{names[h]} {sh:+g}" if sh < 0 else (f"{names[a]} {-sh:+g}" if sh > 0 else 'Pick')
        imp = m.get('implied') or {}
        line = (f"<b>{e(fav)}</b>, total <b>{m['total']}</b> ({e(m['book'])}) · implied {names[a]} {imp.get(a)}, {names[h]} {imp.get(h)}"
                if fav else 'No line found')
        kick = g['kickoff'].split('·')[-1].strip()
        anchor = g['key'].lower()
        idx.append(f"<a href='#{anchor}'><b>{e(names[a])} at {e(names[h])}</b><span>{e(kick)}{wx_tag(g)}</span></a>")
        grids = matchup_grid(a, h, g['offense'][a], g['defense'][h], names) + matchup_grid(h, a, g['offense'][h], g['defense'][a], names)
        teams = ''
        for t, o in ((a, h), (h, a)):
            cards = ''.join(player_card(p, o) for p in g['players'][t])
            teams += f"<h3 class='tm'>{e(names[t])} players <span>against the {e(names[o])} defense</span></h3><div class='cards'>{cards}</div>"
        games.append(f"<section class='band game' id='{anchor}'><div class='in'><h2>{e(g['title'])}, {e(kick)}</h2>"
                     f"<p class='meta'>{e(g['venue'])} · {line}</p>{conditions(g, names)}<div class='grids'>{grids}</div>{teams}</div></section>")
    notes = ''.join(f'<li>{e(n)}</li>' for n in O['notes'])
    srcs = ''.join(f"<li><a href='{e(s['url'])}' target='_blank' rel='noopener'>{e(s['label'])}</a></li>" for s in O['sources'])
    thr = _d.fromisoformat(O['data_through'])
    tpl = open(os.path.join(ROOT, 'src', 'nfl_matchups_template.html')).read()
    out = (tpl.replace('{{LABEL}}', e(O['label'])).replace('{{THROUGH}}', e(thr.strftime('%b ') + str(thr.day)))
           .replace('{{HEADLINE}}', e(O['headline'])).replace('{{DEK}}', e(O['dek'])).replace('{{INDEX}}', ''.join(idx))
           .replace('{{AGREE}}', agree_rows(A)).replace('{{GAMES}}', ''.join(games))
           .replace('{{NOTES}}', notes).replace('{{SOURCES}}', srcs))
    os.makedirs(os.path.join(ROOT, 'site'), exist_ok=True)
    path = os.path.join(ROOT, 'site', 'nfl_matchups.html')
    open(path, 'w').write(out)
    print('wrote', path, '|', len(A), 'lines where every split agrees')

if __name__ == '__main__':
    main(sys.argv[1])
