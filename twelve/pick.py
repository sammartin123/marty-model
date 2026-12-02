"""Rank every priced candidate bet for one day and choose the 12 Days pick.
usage: python3 twelve/pick.py twelve/days/2026-12-02.json

Candidate file: {"date", "sport_rule", "games": [["AWAY","HOME"], ...], "skip": ["names ruled out or uncertain"],
"cands": [[sport, player, game_index, stat, side, line, price, book, quote_date], ...], "sources": [...]}.

Rules (Sam, Dec 2 2026): one pick a day, priced 1.80 to 2.10 decimal (-125 to +110); never an under on goals,
TDs or baskets made (NBA 3-pointers made, NHL goals or points). The call blends the model with the book the same
way as the NFL page (CALL_W = 0.4 model): with one-sided prices the book's fair chance is the implied chance less
2.2 points (half a typical 4.5% hold). The pick is the bet with the highest blended chance among those where the
model also beats the break-even price; stats that failed the out-of-sample check are excluded (see EXCLUDE).
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M

CALL_W = 0.4
LO, HI = -125, 110
HOLD_HALF = 0.022
# Out of sample this season, NBA points and PRA overs came in about 3 points less often than the model said,
# and NHL goals had no skill: none of these can be the pick until that is fixed.
EXCLUDE = {('nba', 'pts'), ('nba', 'pra'), ('nhl', 'goals')}
NOT_ALLOWED_UNDER = {('nba', '3pm'), ('nhl', 'goals'), ('nhl', 'pts'), ('nhl', 'ast')}

def in_band(p):
    return (p < 0 and p >= LO) or (p > 0 and p <= HI) or p == 100

def match(df, name, teams):
    pool = df[df.team.isin(teams)]
    last = name.split()[-1].lower().replace('.', '')
    first = name.split()[0][0].lower()
    m = pool[pool.name.str.lower().str.replace('.', '', regex=False).str.split().str[-1] == last]
    if m.pid.nunique() > 1:
        m = m[m.name.str[0].str.lower() == first]
    if m.pid.nunique() != 1:
        return None
    return m.pid.iloc[-1]

def main(path):
    D = json.load(open(path)); date = pd.Timestamp(D['date'])
    S = M.settings(); out = []
    data = {}
    for c in D['cands']:
        sport, name, gi, stat, side, line, price, book, qdate = c
        if sport not in data:
            data[sport] = M.load_nba() if sport == 'nba' else M.load_nhl()
        df = data[sport]
        teams = D['games'][sport][gi]
        row = dict(sport=sport, player=name, game=' at '.join(teams), stat=stat, side=side, line=line, price=price, book=book, quote_date=qdate)
        if name in D.get('skip', []):
            row['gate'] = 'Status unclear'; out.append(row); continue
        pid = match(df, name, teams)
        if pid is None:
            row['gate'] = 'No match in data'; out.append(row); continue
        h = df[df.pid == pid]
        hl = S.get(sport + '_hl', {})
        s2 = dict(S, hl_min=hl.get('hl_min', S['hl_min']), hl_rate=hl.get('hl_rate', S['hl_rate']))
        pr = M.project(h, stat, date, s2)
        if pr is None:
            row['gate'] = 'Too few games'; out.append(row); continue
        mu, mins, n = pr
        key = f'{sport}_{stat}'
        po = M.p_over(mu, line, S['k'][key], S.get('cal', {}).get(key))
        pm = po if side == 'over' else 1 - po
        imp = M.implied(price); fair = imp - HOLD_HALF
        pc = CALL_W * pm + (1 - CALL_W) * fair
        row.update(name_data=h.name.iloc[-1], team=h.team.iloc[-1], proj=round(mu, 2), minutes=round(mins, 1), games=n,
                   p_model=round(pm, 3), p_book=round(fair, 3), p_call=round(pc, 3), breakeven=round(imp, 3),
                   edge=round(pc - imp, 3), decimal=round(M.decimal(price), 2))
        gate = None
        if not in_band(price): gate = 'Outside 1.80-2.10'
        elif side == 'under' and (sport, stat) in NOT_ALLOWED_UNDER: gate = 'Under not allowed'
        elif (sport, stat) in EXCLUDE: gate = 'Stat failed out-of-sample check'
        elif pm <= imp: gate = 'Model below break-even'
        row['gate'] = gate
        out.append(row)
    R = pd.DataFrame(out)
    live = R[R.gate.isna()].sort_values(['p_call', 'edge'], ascending=False)
    os.makedirs(os.path.join(M.HERE, 'work'), exist_ok=True)
    R.to_csv(os.path.join(M.HERE, 'work', f"ranked_{D['date']}.csv"), index=False)
    cols = ['sport', 'player', 'team', 'stat', 'side', 'line', 'price', 'book', 'proj', 'minutes', 'p_model', 'p_book', 'p_call', 'edge']
    print(live[cols].head(15).to_string(index=False))
    print('\n', R.gate.value_counts(dropna=False).to_string())
    return R, live

if __name__ == '__main__':
    main(sys.argv[1])
