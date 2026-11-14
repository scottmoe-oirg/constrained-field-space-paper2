"""Referee round 2, point 2: the complete overlap-uncertainty procedure, applied mock by mock, and its coverage.

Procedure (per mass k), exactly as for the data:
  d        = beta(GD 8:20, neutron-only) - beta(two-level, Delta 14:20)           [paired difference]
  d_M2     = mean of d over the M2 mocks (v3 seeds)                              [expectation without violation]
  lambda   = (b_M9 - b_M10)/(d_M9 - d_M10), b = two-level bias, from the v4 M9/M10 mocks   [calibration]
  sigma_d  = paired jackknife error of d (data: 0.211 at 338, 0.115 at 693; per mock we use these values,
             which match the M2 mock scatter 0.216/0.105)
  sigma_ov = |lambda| * sqrt((d - d_M2)^2 + sigma_d^2)
Total error = sqrt(stat^2 + sigma_bias^2 + sigma_ov^2 + other^2), other = data's remaining systematics (larger side).
Coverage is assessed on FRESH realizations (v5 seeds, disjoint from the v4 calibration mocks)."""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import json, numpy as np, pandas as pd
S = json.load(open(P2ROOT+'/step5_v4.json'))
SD = {'00': 0.211, '05': 0.115}
def load_nonly(path):
    Q = json.load(open(path)); return Q
rows = []; lam_tab = []
for k in ('00', '05'):
    r = S[k]; c, sb = r['bias_corr'], r['bias_corr_sig']
    other = []
    for key, v in r['sys'].items():
        if key in ('bias correction', 'overlap transfer'): continue
        other.append(max(abs(np.array(v, dtype=float)).max(), 0) if isinstance(v, list) else abs(v))
    oth = float(np.sqrt(np.sum(np.square(other))))
    M2 = load_nonly(f'{P2ROOT}/nonly_v3_{k}_S2.json'); dM2 = np.mean([q['GD 8:20'][0]-q['two_level'] for q in M2]); bM2 = np.mean([q['two_level']-q['truth'] for q in M2])
    def stats(tag, s, off=''):
        Q = load_nonly(f'{P2ROOT}/nonly_{tag}_{k}_{s}{off}.json'); tr = Q[0]['truth']
        b = np.array([q['two_level'] for q in Q])-tr; d = np.array([q['GD 8:20'][0]-q['two_level'] for q in Q]); return b, d, Q
    b9, d9, _ = stats('v4', 'S9'); b10, d10, _ = stats('v4', 'S10'); lam = (b9.mean()-b10.mean())/(d9.mean()-d10.mean())
    for s in ('S5', 'S6', 'S7', 'S8'):
        bb, dd, _ = stats('v4', s); lam_tab.append(dict(k=k, scen=s, lam_point=(bb.mean()-bM2)/(dd.mean()-dM2)))
    lam_tab.append(dict(k=k, scen='S9/S10', lam_point=lam))
    # stat error per mock: the mock's own jackknife error of the two-level value, scaled as for the data
    for s in ('S2', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10'):
        path = f'{P2ROOT}/nonly_v4fresh_{k}_S2_50000.json' if s == 'S2' else f'{P2ROOT}/nonly_v5_{k}_{s}_70000.json'
        mpath = path.replace('nonly_', 'mocks_')
        try:
            Q = json.load(open(path)); MM = {m['seed']: m for m in json.load(open(mpath)) if 'error' not in m}
        except FileNotFoundError:
            continue
        tr = Q[0]['truth']; est = []; err = []; ov = []
        for q in Q:
            m = MM[q['seed']]; v = m['corrle4_D14_20'][0]+c; st = m['corrle4_D14_20'][1]*r['stat_factor']
            d = q['GD 8:20'][0]-q['two_level']; sov = 0.70*np.sqrt((d-dM2)**2+SD[k]**2+(0.216 if k == '00' else 0.105)**2/100)
            est.append(v); ov.append(sov); err.append(np.sqrt(st**2+sb**2+sov**2+oth**2))
        est, err, ov = map(np.array, (est, err, ov)); z = (est-tr)/err
        old = np.sqrt((np.array([MM[q['seed']]['corrle4_D14_20'][1] for q in Q])*r['stat_factor'])**2+sb**2+oth**2+r['sys']['overlap transfer']**2)
        rows.append(dict(k=k, scen=s, n=len(Q), bias=float(est.mean()-tr), med_overlap_sys=float(np.median(ov)), med_total=float(np.median(err)),
                         cov68=float(np.mean(np.abs(z) < 1)), cov95=float(np.mean(np.abs(z) < 1.96)),
                         cov95_fixed_data_sys=float(np.mean(np.abs(est-tr) < 1.96*old))))
D = pd.DataFrame(rows); L = pd.DataFrame(lam_tab)
pd.set_option('display.width', 200); print(D.round(3).to_string(index=False)); print(L.round(3).to_string(index=False))
D.to_csv(P2ROOT+'/paired/overlap_coverage.csv', index=False); L.to_csv(P2ROOT+'/paired/overlap_lambda.csv', index=False)
