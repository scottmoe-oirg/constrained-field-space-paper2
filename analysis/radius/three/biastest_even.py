import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, json, sys, mpmath as mp
sys.path.insert(0, '.'); sys.path.insert(0, P2ROOT+'/radius')
from ep import radius, ETA
from biastest_mp import E0
mp.mp.dps = 50; rng = np.random.default_rng(13)
def run(name, H0, M, ntest=300):
    fc = radius(H0, M)[0]
    z = lambda f: (E0(mp.mpf(f), H0, M, None, None)+E0(-mp.mpf(f), H0, M, None, None))/2/(mp.mpf(ETA)*mp.mpf(f))**2
    z0 = z(mp.mpf(fc)*mp.mpf('1e-18')); neg = viol = 0; worst = 0
    odd = float(abs((E0(mp.mpf(4), H0, M, None, None)-E0(-mp.mpf(4), H0, M, None, None))/2))
    for _ in range(ntest):
        n = int(rng.integers(2, 6)); fs = np.sort(fc*np.exp(rng.uniform(np.log(0.05), np.log(4), n)))
        x = [mp.mpf(f)**2 for f in fs]; V = mp.matrix([[xi**k for xi in x] for k in range(n)]); w = mp.lu_solve(V, mp.matrix([1]+[0]*(n-1)))
        b = 1-sum(w[i]*z(fs[i]) for i in range(n))/z0; u = (fs/fc)**2; bound = float(np.prod(u/(1+u)))
        neg += b < 0; viol += b > bound; worst = max(worst, float(abs(b))/bound)
    print(f"{name:50s} f_c {fc:5.2f}  odd part of E0 at 4B {odd:.2e}  negative {100*neg/ntest:5.1f}%  bound violated {100*viol/ntest:5.1f}%  max|b|/bound {worst:.3g}")
    return dict(name=name, fc=float(fc), frac_neg=neg/ntest, frac_viol=viol/ntest, max_ratio=worst)
gap, g = 252.9/2116, 5.247; out = []
for g3r, gr, g2r in ((0.5, 3, 1), (1, 3, 1), (1, 1.5, 2), (1, 6.3, 1), (2, 3, 1)):
    out.append(run(f'loop N-D-D*: g2={g2r}g g3={g3r}g gap2={gr}gap', [[0, 0, 0], [0, gap, 0], [0, 0, gr*gap]], [[0, g, g2r*g], [g, 0, g3r*g], [g2r*g, g3r*g, 0]]))
json.dump(out, open('biastest_even.json', 'w'), indent=1)
