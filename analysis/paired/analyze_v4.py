"""Summarize the stress-test mocks (v4) and the fresh-realization validation of the bias correction.
Output: v4_summary.csv and printed table."""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, json, glob, pandas as pd, sys
sys.path.insert(0, P2ROOT); import os; os.chdir(P2ROOT)
from step4 import scenario, levels5, ETA, F
S5J = json.load(open(P2ROOT+'/step5_v3.json'))
CORR = {'00': S5J['00']['bias_corr'], '05': S5J['05']['bias_corr']}; SIG = {'00': S5J['00']['bias_corr_sig'], '05': S5J['05']['bias_corr_sig']}
BT = {'00': 3.0, '05': 3.3}
rows = []
for f in sorted(glob.glob(P2ROOT+'/mocks_v4*_*.json')):
    tag, k, s = f.split('/')[-1][:-5].split('_')[1:4] if f.count('_') >= 3 else (None,)*3
    M = [m for m in json.load(open(f)) if 'error' not in m]; tr = M[0]['truth']
    v = np.array([m['corrle4_D14_20'][0] for m in M]); se = np.array([m['corrle4_D14_20'][1] for m in M])
    p = np.array([m['production'][0] for m in M])
    vc = v+CORR[k]; tot = np.sqrt(se**2+SIG[k]**2)
    sc = scenario(k, s, BT[k]); kap = (np.nan, np.nan)
    if 'gx' in sc:
        E, U = levels5(sc, 0, 0); zN = np.array([1, 0, 0, 0, np.sqrt(sc['aN'])]); zD = np.array([0, 1, 0, np.sqrt(sc['aD']), 0])
        th2 = (sc['g']*ETA/(sc['mD']-sc['mN']))**2
        kap = ((zN@U[:, 1])**2/th2, (zD@U[:, 0])**2/th2)
    nf = f.replace('mocks_', 'nonly_')
    amp = np.nan; gd = np.nan
    if os.path.exists(nf):
        Q = json.load(open(nf)); amp = np.mean([q['GD 8:20'][1] for q in Q]); gd = np.mean([q['GD 8:20'][0] for q in Q])-tr
    rows.append(dict(tag=tag, k=k, scen=s, n=len(M), truth=tr, rhoN=kap[0], rhoD=kap[1], bias=v.mean()-tr, bias_se=v.std(ddof=1)/np.sqrt(len(M)),
                     bc_bias=vc.mean()-tr, bc_in_sigma=(vc.mean()-tr)/np.median(tot), sd=v.std(ddof=1),
                     cov68=np.mean(np.abs(vc-tr) < tot), cov95=np.mean(np.abs(vc-tr) < 1.96*tot), prod_bias=p.mean()-tr,
                     nonly_amp_ratio=amp, nonly_GD820_bias=gd))
D = pd.DataFrame(rows); D.to_csv(P2ROOT+'/paired/v4_summary.csv', index=False)
pd.set_option('display.width', 250); print(D.round(3).to_string(index=False))
