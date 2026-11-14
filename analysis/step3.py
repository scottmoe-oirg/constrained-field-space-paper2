"""Step 3: N-Delta mixing correction to the neutron field-even shift with a joint neutron-Delta0 jackknife and correlated fits.

All quantities are computed on the same 864 configurations (common to OCT_N spin sets and DEC_D0), 108 bins of 8, MC order,
and every derived number is propagated replica by replica.

Per replica:
  mN       neutron zero-field mass, correlated 1-exp fit 14:20 (covariance from that replica's configurations)
  mD       Delta zero-field mass (DEC_D0 ZERO, components G11+G22 +parity), correlated 1-exp fit 12:18
  eN[s,f]  neutron spin-set field shifts, production Stage-3/4 joint correlated fit 14:20 (beta_pipe.fit)
  g        N-Delta coupling from the two-level fit to the Delta0 spin-aligned ratios X,Y (pairs with neutron sets a,b)
           C_X(f,t)/C_D(0,t) = A_f [cos^2 e^{-(E_+ - mD)t} + sin^2 e^{-(E_- - mD)t}],  H=[[mN+eN, w],[w, mD+eps_f]], w=g eta f
           correlated chi2 (covariance of the bin means from the jackknife, held fixed within one fit, recomputed per replica? no:
           fixed from the full-sample jackknife -- the weight only affects efficiency; errors are always from the jackknife spread)
  beta_eff(t)   neutron ratio effective shift, O6 in field, spin-set average (ratio.py definition)
  beta_inf(t)   beta_eff(t) corrected for the Delta admixture of the neutron interpolator, exact two-level formula per set and field,
                then O6 in field.
"""
import numpy as np, sys
from scipy.optimize import least_squares
sys.path.insert(0, '.'); import beta_pipe as bp

ETA = 0.001364; F = np.array([1., 2., 4., 8.]); K = bp.K; W6 = bp.W6; N6 = bp.N6
KAP = ['00', '01', '02', '03', '04', '05']
KV = {'00': 0.1567, '01': 0.1566, '02': 0.1565, '03': 0.1564, '04': 0.1562, '05': 0.1546}
MPI = {'00': 337.7, '01': 361.5, '02': 383.8, '03': 404.9, '04': 444.3, '05': 693.0}
BIN = 8; TMAX_EFF = 26


def load(k):
    c = np.load('data/common_cfg.npz'); iN = c['iN']
    Na = np.load(f'data/N_a_k{k}.npy')[iN]; Nb = np.load(f'data/N_b_k{k}.npy')[iN]       # (n,5,48)
    D = np.load(f'data/D0_k{k}.npy')                                                     # (n,9,48,2) labels ZERO,01P,01M,...
    D0 = -0.5*(D[:, 0, :, 0]+D[:, 0, :, 1])
    # spin-aligned Delta0 sets (transition.py convention): X=[G11(PLUS)+G22(MINUS)]/2 <-> neutron a ; Y=[G22(PLUS)+G11(MINUS)]/2 <-> b
    X = np.stack([-0.5*(D[:, 1+2*i, :, 0]+D[:, 2+2*i, :, 1]) for i in range(4)], 1)
    Y = np.stack([-0.5*(D[:, 1+2*i, :, 1]+D[:, 2+2*i, :, 0]) for i in range(4)], 1)
    return Na, Nb, D0, np.stack([X, Y], 1)                                               # DXY (n,2,4,48)


def replicas(n):
    """row sets: index 0 = full sample, 1..J = delete-one-bin."""
    J = n//BIN; rows = np.arange(J*BIN)
    return [rows]+[np.r_[rows[:r*BIN], rows[(r+1)*BIN:]] for r in range(J)]


def jk_se(v):
    v = np.asarray(v); J = len(v); return np.sqrt((J-1)/J*np.sum((v-v.mean(0))**2, 0))


def mass_fit(C, rows, t1, t2):
    t = np.arange(t1, t2+1); Y = C[rows][:, t]; mu = Y.mean(0); c = Y-mu; cov = c.T@c/(len(Y)*(len(Y)-1))
    sig, W = bp.whiten(cov)
    m0 = np.log(mu[0]/mu[1]); A0 = mu[0]*np.exp(m0*t[0])
    s = least_squares(lambda p: W@((p[0]*np.exp(-p[1]*t)-mu)/sig), [A0, m0], xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return s.x[1]


def two_level(mN_s, mD_s, w):
    """returns E_-, E_+, s2 = neutron content of the upper (Delta-like) state = Delta content of the lower state."""
    a, d = mN_s, mD_s; tr = (a+d)/2; disc = np.sqrt(((d-a)/2)**2+w**2)
    return tr-disc, tr+disc, 0.5*(1-((d-a)/2)/disc)


def diag_from_lowest(E, D, w):
    """2x2 [[d,w],[w,D]] whose LOWER eigenvalue is E: (d-E)(D-E)=w^2 -> d = E + w^2/(D-E).
    The measured neutron shift eN is the lowest level (it already contains -w^2/gap); using it as the diagonal
    double-counts the mixing (bug in the 2026-10-18 transition.py, found by the step-4 mocks)."""
    return E+w**2/(D-E)


def delta_model(p, t, mN, mD, eN):
    g = p[0]; out = np.empty((2, 4, len(t)))
    for s in range(2):
        for i in range(4):
            w = g*ETA*F[i]; D = mD+p[5+i]
            Em, Ep, s2 = two_level(diag_from_lowest(mN+eN[s, i], D, w), D, w)
            out[s, i] = p[1+i]*((1-s2)*np.exp(-(Ep-mD)*t)+s2*np.exp(-(Em-mD)*t))
    return out


def ratio_data(DXY, D0, rows, t):
    return (DXY[rows].mean(0)/D0[rows].mean(0))[:, :, t]                                  # (2,4,nt)


def fit_delta(R, Wm, t, mN, mD, eN, p0):
    f = lambda p: Wm@(delta_model(p, t, mN, mD, eN)-R).ravel()
    s = least_squares(f, p0, method='lm', max_nfev=20000, xtol=1e-12, ftol=1e-12)
    return s.x, float(s.fun@s.fun)


def fit_delta_sel(R, Wm, t, mN, mD, eN, p0, fsel=(0, 1, 2)):
    """transition fit restricted to the fields fsel (default f = 1, 2, 4: no f = 8, as in the production O6).
    Wm is block diagonal over the 8 series (set s, field f), series index s*4+f, t fastest.
    Parameters of unselected fields are held at p0 (they do not enter the residual)."""
    nt = len(t); idx = np.concatenate([np.arange((s*4+f)*nt, (s*4+f+1)*nt) for s in range(2) for f in fsel])
    Ws = Wm[np.ix_(idx, idx)]; Rs = R.ravel()[idx]
    free = [0]+[1+f for f in fsel]+[5+f for f in fsel]
    def res(q):
        p = np.array(p0, float).copy(); p[free] = q
        return Ws@(delta_model(p, t, mN, mD, eN).ravel()[idx]-Rs)
    s_ = least_squares(res, np.array(p0, float)[free], method='lm', max_nfev=20000, xtol=1e-12, ftol=1e-12)
    p = np.array(p0, float).copy(); p[free] = s_.x
    return p, float(s_.fun@s_.fun)


def beta_eff(Na, Nb, rows):
    """ratio effective shift (O6 field-even), t = 0..TMAX_EFF-1; also per-set dm (2,4,t)."""
    out = []
    for S in (Na, Nb):
        m = S[rows].mean(0); R = m[1:5]/m[0]
        out.append(np.log(R[:, :-1]/R[:, 1:])[:, :TMAX_EFF])
    dm = np.array(out)                                                                  # (2,4,t)
    z = dm.mean(0)/(ETA*F[:, None])**2
    return K*(W6@z), N6@z, dm


def correction(dm_set, mN, mD, g, eN, eps, t):
    """exact two-level correction to the neutron ratio effective shift: the neutron interpolator overlaps the eigenstates
    with weights cos^2 (lower) and sin^2 (upper); add back -log[(c2+s2 e^{-Dt})/(c2+s2 e^{-D(t+1)})]."""
    corr = np.zeros((2, 4, len(t)))
    for s in range(2):
        for i in range(4):
            w = g*ETA*F[i]; Dd = mD+eps[i]
            Em, Ep, s2 = two_level(diag_from_lowest(mN+eN[s, i], Dd, w), Dd, w)   # s2 = Delta content of the lower state
            D = Ep-Em
            corr[s, i] = np.log((1-s2+s2*np.exp(-D*t))/(1-s2+s2*np.exp(-D*(t+1))))
    dmc = dm_set-corr                     # asymptotic (lower-eigenstate) energy shift per t
    z = dmc.mean(0)/(ETA*F[:, None])**2
    return K*(W6@z)
