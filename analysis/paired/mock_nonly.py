"""Neutron-only (spin geometric-mean) fits on the mock ensembles: regenerate each mock from its seed and fit
R^g_f = sqrt(R^a_f R^b_f) to A e^{-dm t} + c e^{-D_f t} (8:20, 10:20) and with the zero-field fast term (6:20),
D_f from that mock's own Delta-channel gap and coupling (stored in the mock json). Also returns the measured
neutron-side amplitude relative to the two-level prediction from the mock's Delta channel.
Usage: python mock_nonly.py <mockjson> <k> <scen> [nmax]"""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, json, sys, os
from scipy.optimize import least_squares
sys.path.insert(0, P2ROOT); os.chdir(P2ROOT)
from step4 import Noise, scenario
from step3 import ETA, F, K, W6, BIN
from multiprocessing import Pool

fn, k, scen = sys.argv[1], sys.argv[2], sys.argv[3]; nmax = int(sys.argv[4]) if len(sys.argv) > 4 else 10**6
BT = {'00': 3.0, '05': 3.3, '04': 3.2}
M = [m for m in json.load(open(fn)) if 'error' not in m][:nmax]
_nz = None
def init():
    global _nz; _nz = Noise(k)

def c0_fast_gap(C0, t=np.arange(6, 23)):
    Jb = len(C0)//BIN; Xb = C0[:Jb*BIN].reshape(Jb, BIN, -1).mean(1)
    y = Xb.mean(0)[t]; jm = ((Xb.sum(0)[None]-Xb)/(Jb-1))[:, t]
    cov = (Jb-1)/Jb*((jm-jm.mean(0)).T@(jm-jm.mean(0))); L = np.linalg.cholesky(np.linalg.inv(cov))
    m0 = np.log(y[5]/y[6]); A0 = y[5]*np.exp(m0*t[5])
    s = least_squares(lambda p: L.T@(p[0]*np.exp(-p[1]*t)*(1+p[2]*np.exp(-p[3]*t))-y), [A0, m0, 0.5, 0.7],
                      bounds=([0, 0, 0, 0.05], [np.inf, 3, 50, 3]))
    return s.x[3]

def one(m):
    sc = scenario(k, scen, BT[k]); Na, Nb, D0, DXY = _nz.mock(sc, np.random.default_rng(m['seed']))
    gap = m['gap_D14_20'][0]; g = abs(m['g4_D14_20'][0]); g0 = c0_fast_gap(Na[:, 0, :])
    Df = gap/2+np.sqrt(gap**2/4+(g*ETA*F)**2)
    th = 0.5*np.arctan2(2*g*ETA*F, gap); pred = np.tan(th)**2
    res = {}
    for name, t0, fast in (('GD 8:20', 8, False), ('GD 10:20', 10, False), ('GD 12:20', 12, False), ('GDg 6:20', 6, True)):
        t = np.arange(t0, 21); z = np.zeros(4); ar = np.zeros(4)
        for i in range(4):
            Rs, Ls = [], []
            for X in (Na, Nb):
                c0 = X[:, 0, t].mean(0); cf = X[:, i+1, t].mean(0); Rm = cf/c0; Rs.append(Rm); Ls.append((X[:, i+1, t]-Rm*X[:, 0, t])/c0/Rm)
            Rg = np.sqrt(Rs[0]*Rs[1]); lin = Rg*0.5*(Ls[0]+Ls[1]); Jb = len(lin)//BIN
            lb = lin[:Jb*BIN].reshape(Jb, BIN, -1).mean(1); L = np.linalg.cholesky(np.linalg.inv(np.cov(lb.T)/Jb))
            if fast: f = lambda p: L.T@(p[0]*np.exp(-p[1]*t)*(1+p[3]*np.exp(-g0*t))+p[2]*np.exp(-Df[i]*t)-Rg); x0 = [1, 0, 0.01, 0]
            else: f = lambda p: L.T@(p[0]*np.exp(-p[1]*t)+p[2]*np.exp(-Df[i]*t)-Rg); x0 = [1, 0, 0.01]
            p = least_squares(f, x0, xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=20000).x; z[i] = p[1]; ar[i] = p[2]/p[0]
        res[name] = (float(K*(W6@(z/(ETA*F)**2))), float((ar/pred)[0]))
    return dict(seed=m['seed'], truth=m['truth'], two_level=m['corrle4_D14_20'][0], **res)

if __name__ == '__main__':
    with Pool(2, initializer=init) as p: out = p.map(one, M, chunksize=2)
    json.dump(out, open(fn.replace('mocks', 'nonly'), 'w'))
    tr = out[0]['truth']; tl = np.array([o['two_level'] for o in out])
    print(k, scen, len(out), 'two-level bias', round(tl.mean()-tr, 3), '+-', round(tl.std(ddof=1)/np.sqrt(len(out)), 3))
    for nm in ('GD 8:20', 'GD 10:20', 'GD 12:20', 'GDg 6:20'):
        b = np.array([o[nm][0] for o in out]); a = np.array([o[nm][1] for o in out])
        print('  ', nm, 'bias', round(b.mean()-tr, 3), '+-', round(b.std(ddof=1)/np.sqrt(len(out)), 3), 'sd', round(b.std(ddof=1), 3),
              '| amp ratio (N-side measured / Delta-side prediction) mean', round(a.mean(), 3), 'sd', round(a.std(ddof=1), 3),
              '| diff vs two-level mean', round((b-tl).mean(), 3), 'sd', round((b-tl).std(ddof=1), 3), flush=True)
