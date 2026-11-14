"""Paper 2: multi-exponential fits to the neutron field-even ratio R_f(t) = C_f(t)/C_0(t), per spin set.

Model: R_f(t) = A exp(-dm t) [1 + b2 exp(-g t)] + b1 exp(-D t)
  (the Delta level sits at m_Delta for both spin sets: its moment vanishes at first order, so the
   gap to the Zeeman-shifted neutron is D - dm_s; written relative to C_0 that is just exp(-D t))
  D  = Delta-N gap from the Delta channel (14:20 window), fixed  -> slow field-induced N-Delta term (b1 >= 0 expected)
  g  = fast gap from a two-exponential fit of C_0 (6:22), fixed   -> zero-field excited states (optional)
dm is then the asymptotic shift. 'ref' = single exponential (b1=b2=0), the analogue of production.
Jackknife: 124 bins of 8; the temporal covariance of the ratio is from the full-sample jackknife, held fixed.
"""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, csv, json, sys
from scipy.optimize import least_squares
sys.path.insert(0, P2ROOT)
from beta_pipe import ETA, F, K, W6, N6

BIN = 8; AINV = 2116.0
gaps = {r['kappa']: float(r['gap_MeV'])/AINV for r in csv.DictReader(open(P2ROOT+'/step3_D14_20_inputs.csv'))}
gs = {r['kappa']: float(r['g']) for r in csv.DictReader(open(P2ROOT+'/step3_D14_20_inputs.csv'))}
gaps_se = {r['kappa']: float(r['gap_se'])/AINV for r in csv.DictReader(open(P2ROOT+'/step3_D14_20_inputs.csv'))}
KAP = ['0.1567', '0.1566', '0.1565', '0.1564', '0.1562', '0.1546']; MPI = [338, 362, 384, 405, 444, 693]


def bins(a):
    J = len(a)//BIN; return a[:J*BIN].reshape(J, BIN, *a.shape[1:]).mean(1)


def jk_means(b):
    J = len(b); return (b.sum(0)[None]-b)/(J-1)


def c0_fast_gap(C0b, t=np.arange(6, 23)):
    y = C0b.mean(0)[t]; jm = jk_means(C0b)[:, t]; J = len(jm)
    cov = (J-1)/J*((jm-jm.mean(0)).T@(jm-jm.mean(0))); L = np.linalg.cholesky(np.linalg.inv(cov))
    def res(p): A, m, b, g = p; return L.T@(A*np.exp(-m*t)*(1+b*np.exp(-g*t))-y)
    m0 = np.log(y[5]/y[6]); A0 = y[5]*np.exp(m0*t[5])
    s = least_squares(res, [A0, m0, 0.5, 0.7], bounds=([0, 0, 0, 0.05], [np.inf, 3, 50, 3]))
    return s.x[3], s.x[1]


def fitR(y, L, t, D, g, mode):
    if mode == 'ref':
        f = lambda p: L.T@(p[0]*np.exp(-p[1]*t)-y); x0 = [1, 0]
    elif mode == 'g':     # zero-field excited state only (conventional two-state fit)
        f = lambda p: L.T@(p[0]*np.exp(-p[1]*t)*(1+p[2]*np.exp(-g*t))-y); x0 = [1, 0, 0]
    elif mode == 'D':     # upper level at the Delta energy, independent of the neutron's Zeeman shift
        f = lambda p: L.T@(p[0]*np.exp(-p[1]*t)+p[2]*np.exp(-D*t)-y); x0 = [1, 0, 0.01]
    else:
        f = lambda p: L.T@(p[0]*np.exp(-p[1]*t)*(1+p[3]*np.exp(-g*t))+p[2]*np.exp(-D*t)-y); x0 = [1, 0, 0.01, 0]
    s = least_squares(f, x0, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20000)
    return s.x, float(s.fun@s.fun)


def run(k, D, g, mode, t0, t1, cov_mode='fixed', DW=False, GW=0.0):
    t = np.arange(t0, t1+1); out_z = 0; out_j = 0; chis = []; b1s = []
    for s in 'ab':
        arr = np.load(f'{P2ROOT}/data/N_{s}_k{k:02d}.npy'); B = bins(arr); JM = jk_means(B); J = len(B)
        zf = np.zeros(4); zj = np.zeros((J, 4))
        for f in range(4):
            Rj = JM[:, f+1, :][:, t]/JM[:, 0, :][:, t]; R = B[:, f+1, t].mean(0)/B[:, 0, t].mean(0)
            cov = (J-1)/J*((Rj-Rj.mean(0)).T@(Rj-Rj.mean(0))); L = np.linalg.cholesky(np.linalg.inv(cov))
            Df = D if not DW else D/2+np.sqrt(D**2/4+(GW*ETA*F[f])**2)   # upper level E_+ - m_N
            p, c2 = fitR(R, L, t, Df, g, mode); zf[f] = p[1]; chis.append(c2/(len(t)-len(p)))
            if mode not in ('ref', 'g'): b1s.append(p[2]/(F[f]**2))
            for r in range(J):
                Lr = L
                if cov_mode == 'reest':   # second-level jackknife: covariance from the J-1 retained bins
                    keep = np.r_[0:r, r+1:J]; Bk = B[keep]; Sk = Bk.sum(0)
                    JM2 = (Sk[None]-Bk)/(J-2); R2 = JM2[:, f+1, :][:, t]/JM2[:, 0, :][:, t]
                    c2m = (J-2)/(J-1)*((R2-R2.mean(0)).T@(R2-R2.mean(0))); Lr = np.linalg.cholesky(np.linalg.inv(c2m))
                zj[r, f] = fitR(Rj[r], Lr, t, Df, g, mode)[0][1]
        out_z = out_z+0.5*zf; out_j = out_j+0.5*zj
    zf = out_z/(ETA*F)**2; zj = out_j/(ETA*F)**2; J = len(zj)
    C = (J-1)/J*((zj-zj.mean(0)).T@(zj-zj.mean(0)))
    u = N6@zf; se_u = np.sqrt(N6@C@N6); FF = (u/se_u)**2*(J-1)/(J-1)
    from scipy.stats import f as Fd
    return dict(beta=K*(W6@zf), se=abs(K)*np.sqrt(W6@C@W6), beta_f1=K*zf[0], T2=(u/se_u)**2,
                p_O6=float(Fd.sf((u/se_u)**2*(J-1)/(J-1), 1, J-1)), chi2dof=[round(min(chis), 2), round(max(chis), 2)],
                b1_over_f2=[round(min(b1s), 5), round(max(b1s), 5)] if b1s else None)


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'fast':
    res = {}
    for i in map(int, sys.argv[2:]):
        kap, mpi = KAP[i], MPI[i]
        C0b = bins(np.load(f'{P2ROOT}/data/N_a_k{i:02d}.npy')[:, 0, :]); g, m = c0_fast_gap(C0b); res[mpi] = {'g': g}
        for t0 in (6, 8, 9, 10, 12):
            r = run(i, 0.0, g, 'g', t0, 20, 'reest'); res[mpi][f'g {t0}:20'] = r
            print(mpi, 'FAST', t0, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    json.dump(res, open(P2ROOT+'/twostate/twostate_p2_fast_%s.json' % '_'.join(sys.argv[2:]), 'w'), indent=1, default=float)
    sys.exit()

if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'reest':
    res = {}
    for i in map(int, sys.argv[2:]):
        kap, mpi = KAP[i], MPI[i]
        C0b = bins(np.load(f'{P2ROOT}/data/N_a_k{i:02d}.npy')[:, 0, :]); g, m = c0_fast_gap(C0b); D = gaps[kap]
        res[mpi] = {}
        for name, mode, t0, t1 in [('Dw 8:20', 'D', 8, 20), ('Dw 10:20', 'D', 10, 20), ('Dw 12:20', 'D', 12, 20), ('Dw+g 6:20', 'Dg', 6, 20)]:
            r = run(i, D, g, mode, t0, t1, 'reest', DW=True, GW=gs[kap]); res[mpi][name] = r
            print(mpi, 'REEST', name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    json.dump(res, open(P2ROOT+'/twostate/twostate_p2_reest_Dw_%s.json' % '_'.join(sys.argv[2:]), 'w'), indent=1, default=float)
    sys.exit()

if __name__ == '__main__':
    res = {}
    for i, (kap, mpi) in enumerate(zip(KAP, MPI)):
        if len(sys.argv) > 1 and str(i) not in sys.argv[1:]: continue
        C0b = bins(np.load(f'{P2ROOT}/data/N_a_k{i:02d}.npy')[:, 0, :]); g, m = c0_fast_gap(C0b)
        D = gaps[kap]; res[mpi] = dict(D=D, g=g, m=m)
        for name, mode, t0, t1, Dv in [('ref 14:20', 'ref', 14, 20, D), ('ref 8:20', 'ref', 8, 20, D),
                                       ('D 8:20', 'D', 8, 20, D), ('D 10:20', 'D', 10, 20, D), ('D 12:20', 'D', 12, 20, D),
                                       ('D+g 5:20', 'Dg', 5, 20, D), ('D+g 6:20', 'Dg', 6, 20, D),
                                       ('D-1s 8:20', 'D', 8, 20, D-gaps_se[kap]), ('D+1s 8:20', 'D', 8, 20, D+gaps_se[kap])]:
            r = run(i, Dv, g, mode, t0, t1); res[mpi][name] = r
            print(mpi, f'D={D:.4f} g={g:.3f}', name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    json.dump(res, open(P2ROOT+'/twostate/twostate_p2_%s.json' % ('_'.join(sys.argv[1:]) or 'all'), 'w'), indent=1, default=float)
