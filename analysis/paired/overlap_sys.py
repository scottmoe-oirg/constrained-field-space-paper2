"""Overlap-transfer systematic: calibrate the paired difference (neutron-only GD 8:20 minus two-level) against the
overlap-violating mocks, and convert the data's excess over the realistic-mock expectation into a bound on the
two-level bias. Output overlap_sys.json."""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import json, numpy as np, sys
sys.path.insert(0, P2ROOT); from step3 import MPI
J = 108
def mock(k, tag, s):
    Q = json.load(open(f'{P2ROOT}/nonly_{tag}_{k}_{s}.json')); tr = Q[0]['truth']
    d = np.array([q['GD 8:20'][0]-q['two_level'] for q in Q]); a = np.array([q['GD 8:20'][1] for q in Q]); tl = np.array([q['two_level'] for q in Q])
    return d.mean(), d.std(ddof=1), tl.mean()-tr, a.mean(), a.std(ddof=1)
cal = {}
for k in ('00', '05'):
    b2 = mock(k, 'v3', 'S2'); b9 = mock(k, 'v4', 'S9'); b10 = mock(k, 'v4', 'S10')
    lam = (b9[2]-b10[2])/(b9[0]-b10[0])       # two-level bias per unit paired difference (negative)
    cal[k] = dict(diff_S2=b2[0], diff_S2_sd=b2[1], lam=lam, amp_S2=b2[3], amp_S9=b9[3], amp_S10=b10[3])
    print(k, {a: round(v, 3) for a, v in cal[k].items()})
out = {}
for k in ('00', '01', '02', '03', '04', '05'):
    P = json.load(open(f'{P2ROOT}/paired/paired_{k}_geo.json')); gd = np.array(P['GD 8:20']['beta']); tl = np.array(P['two_level'])
    dd = gd-tl; se = float(np.sqrt((J-1)/J*np.sum((dd[1:]-dd[1:].mean())**2)))
    x = MPI[k]; w = (x-MPI['00'])/(MPI['05']-MPI['00'])
    dS2 = (1-w)*cal['00']['diff_S2']+w*cal['05']['diff_S2']; lam = (1-w)*cal['00']['lam']+w*cal['05']['lam']
    exc = dd[0]-dS2; sM2 = (1-w)*0.216/10+w*0.105/10; LAMMAX = 0.70   # largest |lambda| over the opposite-direction scenarios M5,M6,M9,M10
    sys_ = LAMMAX*np.sqrt(exc**2+se**2+sM2**2)
    amp = np.array(P['GD 8:20']['amp_rel'])/np.array(P['GD 8:20']['amp_pred']); ase = float(np.sqrt((J-1)/J*np.sum((amp[1:, 0]-amp[1:, 0].mean())**2)))
    out[k] = dict(mpi=x, diff=float(dd[0]), diff_se=se, diff_S2=dS2, excess=float(exc), lam=lam, overlap_sys=float(sys_), implied_shift=float(-lam*exc), amp_ratio=float(amp[0, 0]), amp_ratio_se=ase)
    print(k, {a: round(v, 3) for a, v in out[k].items()})
json.dump(dict(cal=cal, data=out), open(P2ROOT+'/paired/overlap_sys.json', 'w'), indent=1)
