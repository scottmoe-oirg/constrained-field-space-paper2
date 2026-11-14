"""Table II: injection tests, from the production jackknife of z_f (production.py) and from the independent
implementation (t2fix/indep_beta.py). Multiplying every C_f(t) by exp(-dz eta^2 f^2 t) is a deterministic rescaling under
which the correlated two-exponential fit returns exactly dm -> dm + dz (eta f)^2 (model family closed, chi2 invariant),
so each estimator's response follows from linear algebra on the jackknife of z_f (adapted from the audit's injection_check.py)."""
import numpy as np, json, sys, os
from scipy.stats import f as Fd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beta_pipe as bp
K = bp.K; zinj = 1/K
f = np.array([1., 2, 4, 8]); x = f**2; r = x/64
S = {'S1': np.ones(4), 'S2': 1+0.5*r+0.25*r**2, 'S3': 1/f}
W = {'O6': np.array([64/45, -4/9, 1/45, 0]), 'O8': np.array([4096/2835, -64/135, 4/135, -1/2835]),
     'O4': np.array([4/3, -1/3, 0, 0]), 'f=1': np.eye(4)[0], 'f=2': np.eye(4)[1], 'f=4': np.eye(4)[2], 'f=8': np.eye(4)[3]}
N6 = np.array([-64., 84, -21, 1]); N4 = np.array([[4., -5, 1, 0], [20, -21, 0, 1]])
def gls(C, deg):
    V = np.vander(x, deg+1, increasing=True); Ci = np.linalg.inv(C)
    return Ci@V@np.linalg.solve(V.T@Ci@V, np.eye(deg+1)[0])
out = {}
for src, pat in (('pipe', 'production_zjk_{k}.npy'), ('indep', 't2fix/zjk_{k}_reest.npy')):
    for k, m in (('k00', 338), ('k05', 693)):
        Z = np.load(pat.format(k=k)); z0, zj = Z[0], Z[1:]; J = len(zj); d = zj-zj.mean(0); C = (J-1)/J*d.T@d
        wO4, wO6 = gls(C, 1), gls(C, 2); res = {}
        for sn, s in S.items():
            row = {n: float(w@s) for n, w in W.items()}; row['cov-O4'] = float(wO4@s); row['cov-O6'] = float(wO6@s)
            z = z0+zinj*s; u6 = N6@z; T26 = u6**2/(N6@C@N6); row['T2_O6'] = float(T26); row['p_O6'] = float(Fd.sf(T26, 1, J-1))
            u4 = N4@z; row['T2_O4'] = float(u4@np.linalg.solve(N4@C@N4.T, u4)); res[sn] = row
        res['orig'] = dict(T2_O6=float((N6@z0)**2/(N6@C@N6)), T2_O4=float((N4@z0)@np.linalg.solve(N4@C@N4.T, N4@z0)))
        res['max|w| covO4'] = float(np.abs(wO4).max()); res['max|w| covO6'] = float(np.abs(wO6).max())
        out[f'{src}_{m}'] = res; print(src, m, {sn: {a: round(b, 4) for a, b in res[sn].items()} for sn in S}, res['orig'], flush=True)
json.dump(out, open('injection.json', 'w'), indent=1)
