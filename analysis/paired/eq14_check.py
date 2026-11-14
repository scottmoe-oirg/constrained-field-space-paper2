"""Referee round 2, point 1: accuracy of Eq. (14) (fit of the spin geometric mean with one slow exponential).
Noise-free: build the exact model correlators of each mock scenario (spin-split levels, both sets, all fields), form
R^g_f = sqrt(R^a R^b), fit Eq. (14) with the real data covariance of R^g (so the weighting is realistic), with D_f from the
TRUE gap and coupling, and report (i) the amplitude ratio c/A relative to the two-level prediction tan^2(theta) per field,
(ii) beta_O6 minus truth, and (iii) the same using the f=1 field alone (beta from z_1, amplitude at f=1)."""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, sys, os, json
from scipy.optimize import least_squares
sys.path.insert(0, P2ROOT); os.chdir(P2ROOT)
from step4 import scenario, model_means, levels, levels5
from step3 import load, ETA, F, K, W6, BIN
BT = {'00': 3.0, '05': 3.3}
out = {}
for k in ('00', '05'):
    Na, Nb, D0, DXY = load(k)
    for scen in ('S1', 'S2', 'S3', 'S7', 'S8', 'S9', 'S10'):
        sc = scenario(k, scen, BT[k]); ma, mb, _, _ = model_means(sc); gap = sc['mD']-sc['mN']; g = sc['g']
        res = {}
        for t0, fast in ((8, False), (10, False), (12, False), (6, True)):
            t = np.arange(t0, 21); z = np.zeros(4); ar = np.zeros(4)
            Df = gap/2+np.sqrt(gap**2/4+(g*ETA*F)**2); pred = np.tan(0.5*np.arctan2(2*g*ETA*F, gap))**2
            for i in range(4):
                # data covariance of the geometric-mean ratio
                Ls = []; Rs = []
                for X in (Na, Nb):
                    c0 = X[:, 0, t].mean(0); cf = X[:, i+1, t].mean(0); Rm = cf/c0; Rs.append(Rm); Ls.append((X[:, i+1, t]-Rm*X[:, 0, t])/c0/Rm)
                lin = 0.5*(Ls[0]+Ls[1]); Jb = len(lin)//BIN; lb = lin[:Jb*BIN].reshape(Jb, BIN, -1).mean(1)
                y = np.sqrt((ma[i+1, t]/ma[0, t])*(mb[i+1, t]/mb[0, t]))
                cov = np.cov(lb.T)/Jb*np.outer(y, y); L = np.linalg.cholesky(np.linalg.inv(cov))
                g0 = sc['dN']
                if fast: fn = lambda p: L.T@(p[0]*np.exp(-p[1]*t)*(1+p[3]*np.exp(-g0*t))+p[2]*np.exp(-Df[i]*t)-y); x0 = [1, 0, 0.01, 0]
                else: fn = lambda p: L.T@(p[0]*np.exp(-p[1]*t)+p[2]*np.exp(-Df[i]*t)-y); x0 = [1, 0, 0.01]
                p = least_squares(fn, x0, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=50000).x; z[i] = p[1]; ar[i] = p[2]/p[0]/pred[i]
            zz = z/(ETA*F)**2
            res[f"{'GDg' if fast else 'GD'} {t0}:20"] = dict(beta_err=float(K*(W6@zz)-sc['beta_true']), amp_ratio=ar.round(4).tolist(),
                                                           beta_f1_err=float(K*zz[0]-sc['beta_true']))
        # true neutron-side admixture relative to the two-level prediction, f=1 set a (exact)
        if 'gx' in sc:
            E, U = levels5(sc, 0, 0); zN = np.array([1, 0, 0, 0, np.sqrt(sc['aN'])]); tr = (zN@U[:, 1])**2/(zN@U[:, 0])**2
        else:
            E, U, _ = levels(sc, 0, 0); tr = U[0, 1]**2/U[0, 0]**2
        th2 = np.tan(0.5*np.arctan2(2*g*ETA, gap))**2
        res['true_rhoN_ratio'] = float(tr/th2)
        out[f'{k}_{scen}'] = res
        print(k, scen, 'true rhoN/theta^2', round(tr/th2, 3), {n: (round(v['beta_err'], 4), v['amp_ratio'][0], round(v['beta_f1_err'], 3)) for n, v in res.items() if n != 'true_rhoN_ratio'}, flush=True)
json.dump(out, open(P2ROOT+'/paired/eq14_check.json', 'w'), indent=1)
