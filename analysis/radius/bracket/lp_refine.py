"""Grid-refinement and cutoff test of the discretized Stieltjes-constrained interval (referee round 6, point 1).
Same LP and inputs as bracket_v3.py; varies the number of measure nodes and the upper cutoff of S."""
import numpy as np, json, sys, os
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, '..', '..'))
from scipy.optimize import linprog
from step3 import two_level, diag_from_lowest, ETA, F
import beta_pipe as bp
K = bp.K; W6 = bp.W6; X = np.array([1, 4, 16, 64.])
def zcorr(dm, mN, mD, g, eN, eps, t):
    corr = np.zeros((2, 4, len(t)))
    for s_ in range(2):
        for i in range(4):
            w = g*ETA*F[i]; Dd = mD+eps[i]
            Em, Ep, s2 = two_level(diag_from_lowest(mN+eN[s_, i], Dd, w), Dd, w); D = Ep-Em
            corr[s_, i] = np.log((1-s2+s2*np.exp(-D*t))/(1-s2+s2*np.exp(-D*(t+1))))
    return (dm-corr).mean(0)/(ETA*F[:, None])**2
def lp(y, e, Smin, n=900, cut=1e7):
    S = Smin*np.geomspace(1, cut, n)
    A = np.hstack([1/(S[None, :]+X[:, None]), np.ones((4, 1)), -np.ones((4, 1))])
    obj = np.r_[1/S, 1.0, -1.0]; Aub = np.vstack([A, -A]); bub = np.r_[y+e, -(y-e)]
    lo = linprog(obj, A_ub=Aub, b_ub=bub, bounds=(0, None), method='highs'); hi = linprog(-obj, A_ub=Aub, b_ub=bub, bounds=(0, None), method='highs')
    if lo.status != 0 or hi.status != 0: return np.nan, np.nan
    return lo.fun, -hi.fun
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, '..', '..'); tt = np.arange(26.); out = {}
for k, mpi, fmin in (('00', 338, 6.4), ('05', 693, 4.8)):
    d = np.load(os.path.join(DATA, f'step3_v3_D14_20_k{k}.npz')); p = d['p_le4_12']
    Z = np.array([zcorr(d['dm'][r], d['mN'][r], d['mD'][r], abs(p[r, 0]), d['eN'][r], p[r, 5:9], tt) for r in range(len(d['mN']))])
    zc = Z[:, :, 14:21].mean(2); zf, zj = zc[0], zc[1:]; y = -zf; yj = -zj; J = len(yj)
    sd = np.r_[0, [np.sqrt((J-1)/J*np.sum(((yj[:, i]-yj[:, 0])-(yj[:, i]-yj[:, 0]).mean())**2)) for i in (1, 2, 3)]]
    o6 = K*(W6@zf)
    for kk in (0, 1, 2):
        for n in (225, 900, 3600, 14400):
            for cut in (1e5, 1e7, 1e9):
                lo, hi = lp(y, kk*sd, fmin**2, n, cut)
                key = f'{k}|k{kk}|n{n}|cut{cut:.0e}'
                if not np.isfinite(lo): out[key] = None; print(mpi, key, 'infeasible'); continue
                bl, bh = abs(K)*lo, abs(K)*hi
                out[key] = dict(lo=bl, hi=bh, width=bh-bl, o6=o6, inside=bool(bl-1e-9 <= o6 <= bh+1e-9))
                print(mpi, key, f'[{bl:.5f}, {bh:.5f}] width {bh-bl:.5f} O6 {o6:.5f} {"in" if out[key]["inside"] else "OUT"}')
json.dump(out, open(os.path.join(here, 'lp_refine.json'), 'w'), indent=1)
