"""Field-even neutron beta_M pipeline (mirror of production Stage 3/4 + O6), with error-calibration variants.

Data: data/N_{a,b}_k{00,05}.npy, shape (992, 5, 48): [C0, Ceven_1B, _2B, _4B, _8B] per config, MC order.
Per spin set and field: joint correlated fit of C0(t), Ceven_f(t), t in [tmin,tmax], model A e^{-mt}, (A+dA) e^{-(m+dm)t};
covariance of the mean from the configurations in the sample (Stage 4: rebuilt in every jackknife replica).
dm_even = (dm_a + dm_b)/2; z_f = dm_even/(eta f)^2; beta = K * w6.z ; null u = n6.z.

cov_mode:
  'reest' : production -- temporal covariance re-estimated from the retained configs in each replica
  'fixed' : temporal covariance from the full sample held fixed in every replica (paper-1 moment convention)
"""
import numpy as np
from scipy.optimize import least_squares

ETA = 0.001364; F = np.array([1., 2., 4., 8.])
ALPHA = 1/137.035999; A_FM = 0.1973269804/2.116; K = -(2*ALPHA/9)*A_FM**3*1e4
W6 = np.array([64/45, -4/9, 1/45, 0]); N6 = np.array([-64, 84, -21, 1.])
W4 = np.array([4/3, -1/3, 0, 0]); W2 = np.array([1., 0, 0, 0])
BIN = 8


def model(th, t):
    A, m, dm, dA = th
    return np.r_[A*np.exp(-m*t), (A+dA)*np.exp(-(m+dm)*t)]


def whiten(cov):
    sig = np.sqrt(np.diag(cov)); corr = cov/np.outer(sig, sig); corr = (corr+corr.T)/2
    ev, Q = np.linalg.eigh(corr)
    if ev.min() <= 0: raise np.linalg.LinAlgError(f"non-positive eig {ev.min():.3e}")
    return sig, (Q*(1/np.sqrt(ev)))@Q.T


def fit(means, sig, W, t, x0=None):
    """Identical objective, start and tolerances to Stage 4 correlated_fit."""
    def res(th): return W@((model(th, t)-means)/sig)
    if x0 is None:
        n = len(t); y0 = means[:n]; yb = means[n:]
        g = (y0[:-1] > 0) & (y0[1:] > 0)
        m0 = float(np.median(np.log(y0[:-1][g]/y0[1:][g]))) if g.any() else .8
        A0 = float(np.median(y0*np.exp(m0*t)))
        gb = (yb[:-1] > 0) & (yb[1:] > 0)
        mb = float(np.median(np.log(yb[:-1][gb]/yb[1:][gb]))) if gb.any() else m0
        dA0 = float(np.median(yb*np.exp(mb*t))-A0)
        x0 = [A0, m0, mb-m0, dA0]
    sol = least_squares(res, x0, max_nfev=10000, xtol=1e-12, ftol=1e-12, gtol=1e-12)
    if not sol.success: raise RuntimeError(sol.message)
    return sol.x


class SetData:
    """One spin set at one kappa: per-field (n, 2T) design rows."""
    def __init__(self, arr, tmin, tmax):
        self.t = np.arange(tmin, tmax+1, dtype=float); ti = np.arange(tmin, tmax+1)
        self.Y = [np.concatenate([arr[:, 0, ti], arr[:, f, ti]], 1) for f in (1, 2, 3, 4)]  # list of (n, 2T)

    def stats(self, f, rows):
        Y = self.Y[f][rows]; m = len(Y); mu = Y.mean(0); c = Y-mu
        return mu, c.T@c/(m*(m-1))


def analysis(Sa, Sb, rows, cov_mode='reest', BIN=BIN):
    """Production analysis on configuration list `rows` (bins = consecutive groups of BIN in `rows`).
    Returns z_full (4,), z_jk (J,4)."""
    rows = np.asarray(rows); J = len(rows)//BIN; rows = rows[:J*BIN]
    zf = np.zeros(4); zj = np.zeros((J, 4))
    for S in (Sa, Sb):
        for f in range(4):
            mu, cov = S.stats(f, rows); sig, W = whiten(cov)
            th = fit(mu, sig, W, S.t); zf[f] += 0.5*th[2]
            for r in range(J):
                keep = np.r_[rows[:r*BIN], rows[(r+1)*BIN:]]
                mu_r, cov_r = S.stats(f, keep)
                if cov_mode == 'reest':
                    sig_r, W_r = whiten(cov_r)
                else:  # fixed: full-sample temporal covariance (rescaling is irrelevant to the minimiser)
                    sig_r, W_r = sig, W
                zj[r, f] += 0.5*fit(mu_r, sig_r, W_r, S.t)[2]   # Stage-4 start values, as in production
    return zf/(ETA*F)**2, zj/(ETA*F)**2


def jk_cov(zj):
    J = len(zj); d = zj-zj.mean(0); return (J-1)/J*(d.T@d)


def summarize(zf, zj):
    C = jk_cov(zj)
    u = N6@zf; se_u = np.sqrt(N6@C@N6)
    return dict(beta_O6=K*(W6@zf), se_O6=abs(K)*np.sqrt(W6@C@W6), beta_O2=K*zf[0], se_O2=abs(K)*np.sqrt(C[0, 0]),
                u=u, se_u=se_u, T2=(u/se_u)**2)
