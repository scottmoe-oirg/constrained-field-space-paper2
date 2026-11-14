"""Independent re-implementation of the production field-even beta_M (paper 2, Secs. II-III, App. B).

Written from the manuscript, NOT importing beta_pipe.
 - per spin set s in {a,b}, field f: correlated fit of [C0(t), Cf(t)], t=14..20, model A e^{-m t}, B e^{-(m+dm) t}
   (B = A + dA). Covariance of the mean (N(N-1) normalisation) incl. cross blocks.
 - minimisation by variable projection: for fixed (m, dm) the amplitudes (A,B) are solved by GLS; the 2-d
   nonlinear problem is solved with Nelder-Mead then polished with a Gauss-Newton (scipy least_squares) on
   the Cholesky-whitened residual. Chi^2 uses a Cholesky factor of the correlation matrix (not eigen-whitening).
 - dm_even = (dm_a + dm_b)/2, z_f = dm_even/(eta f)^2, beta = K w.z, K from alpha, a^-1=2.116 GeV.
 - jackknife: 124 bins of 8 consecutive configs; covariance re-estimated per replica ('reest') or held at
   full-sample value ('fixed').
Usage: python indep_beta.py k00 [k05 ...]
"""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import sys, json
import numpy as np
from scipy.optimize import minimize, least_squares
from scipy.stats import f as Fdist

ETA = 0.001364
FS = np.array([1., 2., 4., 8.])
ALPHA = 1/137.035999
HBARC = 0.1973269804
A_FM = HBARC/2.116
K = -(2*ALPHA/9)*A_FM**3*1e4          # beta[1e-4 fm^3] = K * c0
W = {'O2': np.array([1., 0, 0, 0]), 'O4': np.array([4/3, -1/3, 0, 0]),
     'O6': np.array([64/45, -4/9, 1/45, 0]),
     'O8': np.array([4096/2835, -64/135, 4/135, -1/2835]),
     'f1': np.array([1., 0, 0, 0]), 'f2': np.array([0, 1., 0, 0]), 'f4': np.array([0, 0, 1., 0]), 'f8': np.array([0, 0, 0, 1.])}
N6 = np.array([-64., 84, -21, 1])
N4 = np.array([[4., -5, 1, 0], [20, -21, 0, 1]])
T = np.arange(14, 21).astype(float)
BIN = 8


def chol_white(cov):
    s = np.sqrt(np.diag(cov))
    rho = cov/np.outer(s, s)
    L = np.linalg.cholesky((rho+rho.T)/2)
    return s, L


def fit2(y, cov, start=None, polish_only=False):
    s, L = chol_white(cov)
    n = len(T)

    def design(p):
        m, dm = p
        X = np.zeros((2*n, 2)); X[:n, 0] = np.exp(-m*T); X[n:, 1] = np.exp(-(m+dm)*T)
        return X

    def wres_lin(p):
        X = design(p)
        Xw = np.linalg.solve(L, X/s[:, None]); yw = np.linalg.solve(L, y/s)
        c, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        return yw-Xw@c, c

    def chi2(p): return float(np.sum(wres_lin(p)[0]**2))
    if start is None:
        m0 = np.log(y[2]/y[3]); m1 = np.log(y[n+2]/y[n+3]); start = np.array([m0, m1-m0])
    if polish_only:
        p = np.asarray(start, float)
    else:
        r = minimize(chi2, start, method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-12, maxiter=4000))
        p = r.x
    # polish with the full 4-parameter whitened residual
    c = wres_lin(p)[1]

    def full(th):
        A, B, m, dm = th
        mod = np.r_[A*np.exp(-m*T), B*np.exp(-(m+dm)*T)]
        return np.linalg.solve(L, (mod-y)/s)
    sol = least_squares(full, np.r_[c, p], xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000, x_scale='jac')
    return sol.x[3], float(np.sum(sol.fun**2)), sol.x


def analysis(Na, Nb, mode='reest'):
    n = Na.shape[0]; J = n//BIN
    out_full = np.zeros(4); out_jk = np.zeros((J, 4)); chis = []
    for arr in (Na, Nb):
        for fi in range(4):
            Y = np.concatenate([arr[:, 0, 14:21], arr[:, fi+1, 14:21]], 1)[:J*BIN]
            mu = Y.mean(0); d = Y-mu; cov = d.T@d/(len(Y)*(len(Y)-1))
            dm, c2, th = fit2(mu, cov)
            out_full[fi] += 0.5*dm; chis.append(c2)
            for j in range(J):
                keep = np.r_[0:j*BIN, (j+1)*BIN:J*BIN]
                Yr = Y[keep]; mr = Yr.mean(0); dr = Yr-mr; cr = dr.T@dr/(len(Yr)*(len(Yr)-1))
                if mode == 'fixed':
                    cr = cov
                out_jk[j, fi] += 0.5*fit2(mr, cr, start=th[2:], polish_only=True)[0]
    z = out_full/(ETA*FS)**2; zj = out_jk/(ETA*FS)**2
    return z, zj, chis


def summarize(z, zj):
    J = len(zj); d = zj-zj.mean(0); C = (J-1)/J*d.T@d
    res = {k: (float(K*(w@z)), float(abs(K)*np.sqrt(w@C@w))) for k, w in W.items()}
    u = N6@z; su2 = N6@C@N6; T2 = u*u/su2
    q = 1; Fst = T2*(J-q)/(q*(J-1)); p6 = Fdist.sf(Fst, q, J-q)
    u4 = N4@z; C4 = N4@C@N4.T; T24 = float(u4@np.linalg.solve(C4, u4)); q = 2
    p4 = Fdist.sf(T24*(J-q)/(q*(J-1)), q, J-q)
    corr = C/np.sqrt(np.outer(np.diag(C), np.diag(C)))
    res.update(T2_O6=float(T2), p_O6=float(p6), T2_O4=T24, p_O4=float(p4), z=z.tolist(), corr_z=corr.tolist(),
               se_null6=float(np.sqrt(su2)), u6=float(u))
    return res


if __name__ == '__main__':
    out = {}
    for k in sys.argv[1:]:
        Na = np.load(f'{P2ROOT}/data/N_a_{k}.npy'); Nb = np.load(f'{P2ROOT}/data/N_b_{k}.npy')
        for mode in ('reest', 'fixed'):
            z, zj, chis = analysis(Na, Nb, mode)
            r = summarize(z, zj); r['chi2_fullsample'] = chis
            out[f'{k}_{mode}'] = r
            np.save(f'{P2ROOT}/t2fix/zjk_{k}_{mode}.npy', np.vstack([z, zj]))
            print(k, mode, {kk: r[kk] for kk in ('O2', 'O4', 'O6', 'O8', 'f1', 'f2', 'f4', 'f8', 'T2_O6', 'p_O6', 'T2_O4', 'p_O4')}, flush=True)
    json.dump(out, open(f'{P2ROOT}/t2fix/indep_beta_{"_".join(sys.argv[1:])}.json', 'w'), indent=1)
