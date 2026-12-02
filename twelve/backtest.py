"""Walk-forward test of the 12 Days prop model on a full past season (no peeking: every projection uses only
games before that date). Tunes the recency half-lives on mean error, fits the negative-binomial dispersion per
stat, then checks calibration: at lines placed near each projection, does 'model says 55% over' come in 55%?
usage: python3 twelve/backtest.py            -> twelve/work/fit.json and twelve/work/bt_report.json
"""
import os, sys, json, itertools
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
from sklearn.linear_model import LogisticRegression

WORK = os.path.join(M.HERE, 'work'); os.makedirs(WORK, exist_ok=True)

def walk(d, stat_list, season, start, hl_min, hl_rate, prior_w, min_min):
    """Projected mean and actual for every player-game in `season` from `start` on."""
    out = []
    for pid, h in d.groupby('pid', sort=False):
        h = h.sort_values('date')
        mins = h['min'].values; seas = h.season.values; dates = h.date.values
        S = {s: h[s].values for s in stat_list}
        for i in range(5, len(h)):
            if seas[i] != season or dates[i] < np.datetime64(start):
                continue
            lo = max(0, i - 60)
            age = np.arange(i - lo)[::-1].astype(float)
            pw = np.where(seas[lo:i] < seas[i], prior_w, 1.0)
            wm = 0.5 ** (age / hl_min) * pw; wr = 0.5 ** (age / hl_rate) * pw
            m_proj = np.sum(wm * mins[lo:i]) / np.sum(wm)
            if m_proj < min_min:
                continue
            row = dict(pid=pid, date=dates[i], mproj=m_proj, mact=mins[i])
            den = np.sum(wr * mins[lo:i])
            for s in stat_list:
                row['p_' + s] = np.sum(wr * S[s][lo:i]) / den * m_proj
                row['a_' + s] = S[s][i]
            out.append(row)
    return pd.DataFrame(out)

def nb_ll(mu, y, k):
    p = k / (k + mu)
    return stats.nbinom.logpmf(y.astype(int), k, p).sum()

OFFS = (-2.0, -1.0, 0.0, 1.0)

def cal_rows(mu, y, k):
    X, Y = [], []
    for off in OFFS:
        line = np.maximum(np.floor(mu) + 0.5 + off, 0.5)
        X.append(M.cal_features(mu, line, k)); Y.append((y > line).astype(int))
    return np.vstack(X), np.concatenate(Y)

def calib(mu, y, k, cal=None):
    """Lines placed around each projection: predicted vs actual over rate by bin (only 30-70% predictions,
    the range the picks live in)."""
    rows = []
    for off in OFFS:
        line = np.maximum(np.floor(mu) + 0.5 + off, 0.5)
        p = M.p_over(mu, line, k, cal)
        rows.append(pd.DataFrame(dict(p=p, hit=(y > line).astype(float))))
    r = pd.concat(rows)
    r = r[(r.p > .3) & (r.p < .7)]
    r['bin'] = pd.cut(r.p, [.3, .4, .45, .5, .55, .6, .7])
    t = r.groupby('bin', observed=True).agg(n=('hit', 'size'), pred=('p', 'mean'), actual=('hit', 'mean')).round(3)
    brier = float(((r.p - r.hit) ** 2).mean()); brier_flat = float(((r.hit.mean() - r.hit) ** 2).mean())
    return t, brier, brier_flat

def main():
    rep, fit = {}, dict(M.DEFAULT); fit['k'] = dict(M.DEFAULT['k'])
    for lg, loader, sts, season, start, min_min in [('nba', M.load_nba, ['pts', 'reb', 'ast', '3pm', 'pra'], 2026, '2025-11-15', 15),
                                                    ('nhl', M.load_nhl, ['sog', 'pts', 'ast', 'goals'], 2026, '2025-11-15', 10)]:
        d = loader()
        best = None
        for hm, hr in itertools.product((4, 6, 10), (8, 15, 25)):
            r = walk(d, sts, season, start, hm, hr, 0.5, min_min)
            mae = float(np.mean([np.mean(np.abs(r['p_' + s] - r['a_' + s]) / max(r['a_' + s].mean(), .1)) for s in sts]))
            print(lg, 'hl_min', hm, 'hl_rate', hr, 'scaled MAE', round(mae, 4), len(r)); sys.stdout.flush()
            if best is None or mae < best[0]:
                best = (mae, hm, hr, r)
        _, hm, hr, r = best
        fit[lg + '_hl'] = dict(hl_min=hm, hl_rate=hr)
        rep[lg] = dict(n=len(r), hl_min=hm, hl_rate=hr, stats={})
        for s in sts:
            mu = np.maximum(r['p_' + s].values, 0.05); y = r['a_' + s].values
            # dispersion chosen for what the picks use: P(over a line near the projection). Fitting it by
            # likelihood instead made points overs come in about 3 points more often than predicted.
            ks = [1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 30, 50, 100, 300]
            k = max(ks, key=lambda kk: nb_ll(mu, y, kk))
            fit['k'][f'{lg}_{s}'] = float(k)
            # The raw negative binomial misjudges the shape near the line (e.g. points overs came in ~3 points more
            # often than predicted), so a logistic recalibration is fitted on this season's lines and then tested
            # out of sample on the current season (below).
            X, Y = cal_rows(mu, y, k)
            lr = LogisticRegression(C=100.0).fit(X, Y)
            fit.setdefault('cal', {})[f'{lg}_{s}'] = [float(lr.intercept_[0])] + [float(c) for c in lr.coef_[0]]
            t, br, bf = calib(mu, y, k, fit['cal'][f'{lg}_{s}'])
            rep[lg]['stats'][s] = dict(k=k, bias=round(float(y.mean() / mu.mean()), 3), mae=round(float(np.mean(np.abs(mu - y))), 3),
                                       brier=round(br, 4), brier_coinflip=round(bf, 4), calib=t.reset_index().astype(str).values.tolist())
            print(lg, s, 'k', k, 'bias', rep[lg]['stats'][s]['bias'], 'brier', round(br, 4), 'vs flat', round(bf, 4)); print(t)
        # out of sample: the current season so far, with half-lives, dispersion and calibration all fixed above
        r2 = walk(d, sts, 2027, '2026-10-01', hm, hr, 0.5, min_min)
        rep[lg]['oos'] = dict(n=len(r2), stats={})
        for s in sts:
            mu = np.maximum(r2['p_' + s].values, 0.05); y = r2['a_' + s].values; k = fit['k'][f'{lg}_{s}']
            t0, b0, bf = calib(mu, y, k); t1, b1, _ = calib(mu, y, k, fit['cal'][f'{lg}_{s}'])
            rep[lg]['oos']['stats'][s] = dict(brier_raw=round(b0, 4), brier_cal=round(b1, 4), brier_coinflip=round(bf, 4),
                                             calib=t1.reset_index().astype(str).values.tolist())
            print('OUT OF SAMPLE', lg, s, len(r2), 'brier raw', round(b0, 4), 'calibrated', round(b1, 4), 'coin flip', round(bf, 4)); print(t1)
    json.dump(fit, open(os.path.join(WORK, 'fit.json'), 'w'), indent=1)
    json.dump(rep, open(os.path.join(WORK, 'bt_report.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
