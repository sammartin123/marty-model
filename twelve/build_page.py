"""Build the 12 Days of Picks page from twelve/picks.json and the backtest report.
usage: python3 twelve/build_page.py   -> twelve/site/index.html (publish to the 12 Days artifact)"""
import os, json, html, datetime as dt

HERE = os.path.dirname(os.path.abspath(__file__))
STAT = {'ast': 'assists', 'reb': 'rebounds', 'pts': 'points', '3pm': 'threes made', 'pra': 'pts + reb + ast',
        'sog': 'shots on goal', 'goals': 'goals', 'td': 'anytime TD', 'rush': 'rushing yards', 'rec': 'receiving yards',
        'pass': 'passing yards', 'recs': 'receptions', 'spread': 'spread', 'total': 'total', 'ml': 'moneyline'}

def e(x):
    return html.escape(str(x))

def am(p):
    return f'+{p}' if p > 0 else str(p)

def pct(x):
    return f'{100 * x:.0f}%'

def bet_text(p):
    if p['stat'] in ('spread', 'ml', 'total'):
        return p.get('label', '')
    if p['stat'] == 'td':
        return f"{p['player']} anytime TD"
    return f"{p['player']} {p['side']} {p['line']} {STAT.get(p['stat'], p['stat'])}"

def proj_text(p):
    # NBA/NHL props carry minutes; NFL picks carry a plain projection string and minutes 'n/a'
    if isinstance(p.get('minutes'), (int, float)):
        return f"{p['proj']} {e(STAT.get(p['stat'], p['stat']))} in about {p['minutes']:.0f} minutes"
    return e(p['proj'])

def runner_bet(r):
    if r['stat'] in ('spread', 'ml', 'total'):
        return r.get('bet', r.get('label', ''))
    if r['stat'] == 'td':
        return 'anytime TD'
    return f"{r['side']} {r['line']} {STAT.get(r['stat'], r['stat'])}"

def main():
    P = json.load(open(os.path.join(HERE, 'picks.json')))
    bt = json.load(open(os.path.join(HERE, 'work', 'bt_report.json')))
    days = P['days']
    done = [d for d in days if d.get('result') in ('win', 'loss', 'push', 'void')]
    w = sum(d['result'] == 'win' for d in done); l = sum(d['result'] == 'loss' for d in done)
    units = sum(d.get('units', 0) for d in done)
    cur = next((d for d in reversed(days) if d.get('pick') and d.get('result') is None), None)

    # today's card
    if cur:
        p = cur['pick']
        today = f'''<section class="today" aria-labelledby="todayH">
  <div class="eyebrow">Day {cur['day']} of 12 · {e(dt.date.fromisoformat(cur['date']).strftime('%a %b %-d'))} · {e(p['game'])}</div>
  <h1 id="todayH">{e(bet_text(p))}</h1>
  <div class="price"><b>{am(p['price'])}</b><span>{p['decimal']:.2f}x at {e(p['book'])}</span></div>
  <div class="meter" role="img" aria-label="Chance this hits: model {pct(p['p_model'])}, book {pct(p['p_book'])}, blended {pct(p['p_call'])}, break-even {pct(1/p['decimal'])}">
    <div class="bar"><i style="width:{100*p['p_call']:.1f}%"></i><s style="left:{100/p['decimal']:.1f}%"></s></div>
    <div class="legend"><span>Blended chance <b>{pct(p['p_call'])}</b></span><span>Model {pct(p['p_model'])}</span><span>Book {pct(p['p_book'])}</span><span>Break-even {pct(1/p['decimal'])}</span></div>
  </div>
  <p>{e(p['why'])}</p>
  <p class="dim"><b>Projection:</b> {proj_text(p)}. <b>Season:</b> {e(p['hits'])}.</p>
  <p class="dim"><b>What could sink it:</b> {e(p['risk'])}</p>
</section>'''
        runners = ''.join(f"<tr><td>{e(r.get('player') or r.get('label', ''))} <span class='dim'>{e(r['team'])}</span></td><td>{e(runner_bet(r))}</td>"
                          f"<td>{am(int(r['price']))} <span class='dim'>{e(r['book'])}</span></td><td>{pct(r['p_model'])}</td><td><b>{pct(r['p_call'])}</b></td></tr>"
                          for r in cur.get('runners', []))
        runners_html = f'''<section aria-labelledby="runH"><h2 id="runH">Next best today</h2>
  <div class="scroll"><table><thead><tr><th>Player</th><th>Bet</th><th>Price</th><th>Model</th><th>Blended</th></tr></thead><tbody>{runners}</tbody></table></div>
  <p class="dim">Only bets priced -125 to +110, ranked by blended chance. Blended = 40% model, 60% book, the same weighting the NFL page uses.</p></section>''' if runners else ''
    else:
        today = '<section class="today"><h1>Next pick posts at noon ET</h1></section>'; runners_html = ''

    # the twelve days
    cells = []
    for d in days:
        p = d.get('pick'); r = d.get('result')
        state = r or ('live' if p else 'upcoming')
        lab = {'win': 'Won', 'loss': 'Lost', 'push': 'Push', 'void': 'Void', 'live': 'Today' if d is cur else 'Pending', 'upcoming': 'Upcoming'}[state]
        body = f"<b>{e(bet_text(p))}</b><span>{am(p['price'])} · {e(p['book'])}</span>" if p else f"<span class='dim'>{e(d['sport'])} pick</span>"
        cells.append(f"<li class='d {state}'><div class='dn'>Day {d['day']}<span>{e(dt.date.fromisoformat(d['date']).strftime('%a %b %-d'))}</span></div>{body}<em>{lab}</em></li>")
    grid = '<ol class="grid">' + ''.join(cells) + '</ol>'

    # backtest summary (out of sample, current season)
    rows = []
    for lg in ('nba', 'nhl'):
        for s, v in bt[lg].get('oos', {}).get('stats', {}).items():
            gain = v['brier_coinflip'] - v['brier_cal']
            rows.append(f"<tr><td>{lg.upper()}</td><td>{e(STAT.get(s, s))}</td><td>{bt[lg]['oos']['n']:,}</td><td>{v['brier_cal']:.3f}</td><td>{v['brier_coinflip']:.3f}</td><td class='{'pos' if gain > .005 else 'neg'}'>{'Usable' if gain > .005 and (lg, s) not in (('nba', 'pts'), ('nba', 'pra')) else 'Not used'}</td></tr>")
    trust = f'''<section aria-labelledby="trustH"><h2 id="trustH">How far to trust it</h2>
  <p>The prop model projects each player from his recent games (minutes or ice time times his per-minute rate, weighted toward the latest games) and turns that into a chance of clearing the line. It was tuned on the whole 2025-26 season and then tested blind on this season so far. The test sets lines around each projection and checks whether "55% over" really comes in 55% of the time. Lower error scores beat a coin flip.</p>
  <div class="scroll"><table><thead><tr><th>League</th><th>Stat</th><th>Player-games</th><th>Error</th><th>Coin flip</th><th>Verdict</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
  <p class="dim">Rebounds, assists, threes and NHL shots and points held up. NBA points and points+rebounds+assists overs came in about 3 points less often than predicted this season, and NHL goals had no skill, so those are never the pick. These tests use lines placed near the projection, not real sportsbook lines, so the edge against bet365 itself is untested. Each day is a separate bet: at a true 58% chance per pick, winning at least 7 of 12 happens about 60% of the time, and all 12 about 1 time in 700.</p>
</section>'''

    if cur and cur['pick']['sport'] == 'nfl':
        trust = trust.replace('</section>', '''  <p class="dim">NFL days use the main MartyMakesMoneyModel game simulator instead (100,000 sims of the game). Over 694 backtest games it picked 66% of winners (the book favourite won 68%) and went 337-346 against the closing spread, so a game-line pick leans mostly on the book: the blended chance is 40% model, 60% book.</p>
</section>''')
    rec = f"{w}-{l}" if done else '0-0'
    page = f'''<title>12 Days of Picks</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:ital,wght@0,600;1,700;1,800&family=Barlow:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
/* Layout: one dark broadcast column in the MartyMakesMoney red and gold; today's ticket on top, the 12-day board, then the evidence. Single dark theme by choice. */
:root{{color-scheme:dark;--bg:#150506;--panel:#220a0c;--line:#4a1c1f;--ink:#fbf3ea;--dim:#cbb0aa;--red:#b41614;--gold:#f0bf23;--win:#35d08a;--loss:#ff6b78;
--display:'Barlow Condensed','Arial Narrow',sans-serif;--body:'Barlow',system-ui,sans-serif;--mono:'JetBrains Mono',ui-monospace,monospace}}
*{{box-sizing:border-box}}
body{{background:var(--bg);color:var(--ink);font:16px/1.5 var(--body);padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:0 48px}}
.wrap{{max-width:620px;margin:0 auto;display:flex;flex-direction:column;gap:36px}}
header{{background:var(--red);margin-inline:calc(-1*max(16px,env(safe-area-inset-left,0px)));padding:18px max(16px,env(safe-area-inset-left,0px)) 20px;border-bottom:3px solid var(--gold)}}
header .in{{max-width:620px;margin:0 auto;display:flex;justify-content:space-between;align-items:end;gap:12px;flex-wrap:wrap}}
.brand{{font:italic 800 28px/1 var(--display);text-transform:uppercase}} .brand b{{color:var(--gold)}}
.rec{{font:600 13px var(--mono);color:#fff3d6}} .rec b{{font-size:20px}}
.eyebrow{{font:600 11px var(--mono);letter-spacing:1.2px;text-transform:uppercase;color:var(--dim)}}
h1,h2{{font-family:var(--display);font-style:italic;font-weight:800;text-transform:uppercase;line-height:1;margin:0;text-wrap:balance}}
h1{{font-size:40px}} h2{{font-size:28px}}
section{{display:flex;flex-direction:column;gap:12px}}
.today{{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--gold);padding:18px;border-radius:4px}}
.price{{display:flex;align-items:baseline;gap:12px}} .price b{{font:italic 800 44px/1 var(--display);color:var(--gold)}} .price span{{font:13px var(--mono);color:var(--dim)}}
.bar{{position:relative;height:12px;background:#3a1518;border-radius:2px}} .bar i{{position:absolute;inset:0 auto 0 0;background:var(--win);border-radius:2px}} .bar s{{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--ink)}}
.legend{{display:flex;flex-wrap:wrap;gap:6px 14px;font:12px var(--mono);color:var(--dim);margin-top:6px}} .legend b{{color:var(--win)}}
p{{margin:0;color:#e6d2cc}} .dim{{color:var(--dim);font-size:14px}}
.grid{{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:8px}}
.d{{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:10px;display:flex;flex-direction:column;gap:4px;min-width:0}}
.d b{{font-size:14px;line-height:1.25}} .d span{{font:12px var(--mono);color:var(--dim)}}
.dn{{font:italic 700 18px/1 var(--display);text-transform:uppercase;display:flex;justify-content:space-between;gap:6px}} .dn span{{font:11px var(--mono);font-style:normal}}
.d em{{font:600 11px var(--mono);font-style:normal;text-transform:uppercase;letter-spacing:.8px;color:var(--dim)}}
.d.live{{border-color:var(--gold)}} .d.live em{{color:var(--gold)}} .d.win em{{color:var(--win)}} .d.loss em{{color:var(--loss)}} .d.upcoming{{opacity:.7}}
.scroll{{overflow-x:auto}} table{{width:100%;border-collapse:collapse;font:12.5px var(--mono);font-variant-numeric:tabular-nums}}
th{{text-align:left;font-weight:400;color:var(--dim);font-size:10.5px;text-transform:uppercase;letter-spacing:.8px;border-bottom:1px solid var(--line);padding:6px 4px}}
td{{padding:7px 4px;border-bottom:1px solid #331214;vertical-align:top}} .pos{{color:var(--win)}} .neg{{color:var(--loss)}}
a{{color:var(--gold)}} ul{{margin:0;padding-left:18px;color:var(--dim);font-size:13px}}
@media (max-width:420px){{h1{{font-size:32px}}}}
</style>
<header><div class="in"><div class="brand">12 Days <b>of</b> Picks</div><div class="rec">Record <b>{rec}</b> · {units:+.2f}u</div></div></header>
<div class="wrap" style="margin-top:24px">
{today}
<section aria-labelledby="gridH"><h2 id="gridH">The twelve days</h2>{grid}<p class="dim">{e(P['rules'])}</p></section>
{runners_html}
{trust}
<section><div class="eyebrow">Sources</div><ul>{''.join(f'<li><a href="{e(s["url"])}" target="_blank" rel="noopener">{e(s["label"])}</a></li>' for s in P.get('sources', []))}</ul>
<p class="dim">MartyMakesMoneyModel · model estimates, not guarantees. Confirm the price in your own book: the pick only holds at the price shown or better.</p></section>
</div>'''
    os.makedirs(os.path.join(HERE, 'site'), exist_ok=True)
    open(os.path.join(HERE, 'site', 'index.html'), 'w').write(page)
    print('wrote twelve/site/index.html')

if __name__ == '__main__':
    main()
