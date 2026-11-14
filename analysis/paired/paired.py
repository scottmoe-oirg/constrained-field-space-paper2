"""Paired comparison (referee point 3): neutron-only multi-exponential fits vs the two-level corrected value,
on the same 864 common configurations and the same 108 delete-one-bin replicas.

Neutron-only: per spin set and field, R_f(t)=C_f/C_0 fitted to A e^{-dm t} + c e^{-D_f t} (mode D) or with the
zero-field fast term A e^{-dm t}[1+b e^{-g0 t}] + c e^{-D_f t} (mode Dg). D_f = Delta/2 + sqrt(Delta^2/4+(g eta f)^2),
with Delta and g (f<=4 fit) taken replica by replica from step3_v3_D14_20 -- so the gap is the only Delta-channel input.
Covariance of R per replica from the bin-averaged linearised ratio (re-estimated in every replica).
Two-level: constant fit 14:20 of binf_le4_12, per replica, plus nothing else (bias correction is a constant shift).
Usage: python paired.py <k> -> paired_k.json
"""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, json, sys
from scipy.optimize import least_squares
sys.path.insert(0, P2ROOT)
import os; os.chdir(P2ROOT)
from step3 import load, replicas, ETA, F, K, W6, N6, BIN, MPI

k = sys.argv[1]
Na, Nb, D0, DXY = load(k); n = len(D0); R = replicas(n); J = len(R)-1
s3 = np.load(f'step3_v3_D14_20_k{k}.npz'); gap = s3['mD']-s3['mN']; g = np.abs(s3['p_le4_12'][:, 0])

def cfit_rep(Y):
    """constant fit with the jackknife covariance of the replicas; returns per-replica values (weights fixed from replicas)"""
    Rr = Y[1:]; d = Rr-Rr.mean(0); C = (J-1)/J*(d.T@d); Ci = np.linalg.inv(C); w = Ci.sum(1)/Ci.sum(); return Y@w

def c0_fast_gap(C0, rows, t=np.arange(6, 23)):
    X = C0[rows]; Jb = len(rows)//BIN; Xb = X[:Jb*BIN].reshape(Jb, BIN, -1).mean(1)
    y = Xb.mean(0)[t]; jm = (Xb.sum(0)[None]-Xb)/(Jb-1); jm = jm[:, t]
    cov = (Jb-1)/Jb*((jm-jm.mean(0)).T@(jm-jm.mean(0))); L = np.linalg.cholesky(np.linalg.inv(cov))
    m0 = np.log(y[5]/y[6]); A0 = y[5]*np.exp(m0*t[5])
    s = least_squares(lambda p: L.T@(p[0]*np.exp(-p[1]*t)*(1+p[2]*np.exp(-p[3]*t))-y), [A0, m0, 0.5, 0.7],
                      bounds=([0, 0, 0, 0.05], [np.inf, 3, 50, 3]))
    return s.x[3]

g0 = c0_fast_gap(Na[:, 0, :], R[0])

def fit(y, L, t, D, mode):
    if mode == 'D':
        f = lambda p: L.T@(p[0]*np.exp(-p[1]*t)+p[2]*np.exp(-D*t)-y); x0 = [1, 0, 0.01]
    else:
        f = lambda p: L.T@(p[0]*np.exp(-p[1]*t)*(1+p[3]*np.exp(-g0*t))+p[2]*np.exp(-D*t)-y); x0 = [1, 0, 0.01, 0]
    s = least_squares(f, x0, xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=20000)
    return s.x, float(s.fun@s.fun)

WIN = [('D', 8, 20), ('D', 10, 20), ('D', 12, 20), ('Dg', 6, 20)]
if len(sys.argv) > 2 and sys.argv[2] == 'geo':
    WIN = [('GD', 8, 20), ('GD', 10, 20), ('GD', 12, 20), ('GDg', 6, 20)]
out = {}
for mode, t0, t1 in WIN:
    t = np.arange(t0, t1+1); beta = np.zeros(J+1); chi = []; amp = []; ampr = np.zeros((J+1, 4)); predr = np.zeros((J+1, 4))
    for r, rows in enumerate(R):
        Df = gap[r]/2+np.sqrt(gap[r]**2/4+(g[r]*ETA*F)**2)
        z = np.zeros(4)
        if mode.startswith('G'):
            Jb = len(rows)//BIN
            for i in range(4):
                Rs = []; Ls = []
                for N in (Na, Nb):
                    X = N[rows]; c0 = X[:, 0, t].mean(0); cf = X[:, i+1, t].mean(0); Rm = cf/c0
                    Rs.append(Rm); Ls.append((X[:, i+1, t]-Rm*X[:, 0, t])/c0/Rm)
                Rg = np.sqrt(Rs[0]*Rs[1]); lin = Rg*0.5*(Ls[0]+Ls[1])
                lb = lin[:Jb*BIN].reshape(Jb, BIN, -1).mean(1); cov = np.cov(lb.T)/Jb; L = np.linalg.cholesky(np.linalg.inv(cov))
                p, c2 = fit(Rg, L, t, Df[i], mode[1:]); z[i] = p[1]; ampr[r, i] = p[2]/p[0]
                w = g[r]*ETA*F[i]; th = 0.5*np.arctan2(2*w, gap[r]); predr[r, i] = np.tan(th)**2   # two-level sin^2/cos^2
                if r == 0: chi.append(c2/(len(t)-len(p))); amp.append(p[2]/F[i]**2)
            beta[r] = K*(W6@(z/(ETA*F)**2)); continue
        for N in (Na, Nb):
            X = N[rows]; Jb = len(rows)//BIN
            for i in range(4):
                c0 = X[:, 0, t].mean(0); cf = X[:, i+1, t].mean(0); Rm = cf/c0
                lin = (X[:, i+1, t]-Rm*X[:, 0, t])/c0                       # linearised ratio per configuration
                lb = lin[:Jb*BIN].reshape(Jb, BIN, -1).mean(1); cov = np.cov(lb.T)/Jb
                L = np.linalg.cholesky(np.linalg.inv(cov))
                p, c2 = fit(Rm, L, t, Df[i], mode); z[i] += 0.5*p[1]
                if r == 0: chi.append(c2/(len(t)-len(p))); amp.append(p[2]/F[i]**2)
        beta[r] = K*(W6@(z/(ETA*F)**2))
    out[f'{mode} {t0}:{t1}'] = dict(beta=beta.tolist(), chi2dof=chi, amp_over_f2=amp, amp_rel=ampr.tolist(), amp_pred=predr.tolist())
    print(MPI[k], mode, t0, t1, round(beta[0], 3), 'chi2', np.round(chi, 2), 'amp/f2', np.round(amp, 4), flush=True)
two = cfit_rep(s3['binf_le4_12'][:, 14:21]); out['two_level'] = two.tolist()
eta = ETA; out['amp_pred'] = float((g[0]*eta/gap[0])**2)
json.dump(out, open(f'{P2ROOT}/paired/paired_{k}{"_geo" if len(sys.argv) > 2 else ""}.json', 'w'))
se = lambda v: float(np.sqrt((J-1)/J*np.sum((v[1:]-v[1:].mean())**2)))
for key, v in out.items():
    if isinstance(v, dict):
        b = np.array(v['beta']); dlt = b-two
        if 'amp_rel' in v and key.startswith('G'):
            rr = np.array(v['amp_rel'])/np.array(v['amp_pred']); print('   measured/predicted neutron-side amplitude by field:', ' '.join(f"{rr[0,i]:.2f}({se(rr[:,i]):.2f})" for i in range(4)))
        print(f"{MPI[k]} {key}: {b[0]:.3f}({se(b):.3f})  two-level {two[0]:.3f}({se(two):.3f})  diff {dlt[0]:+.3f}({se(dlt):.3f})  corr {np.corrcoef(b[1:], two[1:])[0,1]:.2f}")
