"""High-precision stencil-bias test: sign and the Stieltjes bound prod u/(1+u), u = (f/f_c)^2 with f_c from ep.radius.
E0 via mpmath symmetric eigensolver at 50 digits; z(0) from a Richardson-free exact limit (tiny f at 50 digits)."""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, json, sys, mpmath as mp
sys.path.insert(0, '.'); sys.path.insert(0, P2ROOT+'/radius'); from ep import radius, ETA
from params import params
mp.mp.dps = 50; rng = np.random.default_rng(11)
def E0(f, H0, M, D1, D2):
    n = len(H0); A = mp.matrix(n, n)
    for i in range(n):
        for j in range(n): A[i, j] = mp.mpf(H0[i][j]) + mp.mpf(ETA)*f*mp.mpf(M[i][j])
        if D1: A[i, i] += mp.mpf(D1[i])*f
        if D2: A[i, i] += mp.mpf(D2[i])*f*f
    return min(mp.eigsy(A, eigvals_only=True))
def run(name, H0, M, D1=None, D2=None, spinavg=False, ntest=300):
    fc = radius(H0, M, D1, D2)[0]
    if spinavg: fc = min(fc, radius(H0, M, [-d for d in D1], D2)[0])
    def z(f):
        f = mp.mpf(f)
        e = E0(f, H0, M, D1, D2) if not spinavg else (E0(f, H0, M, D1, D2)+E0(f, H0, M, [-d for d in D1], D2))/2
        return e/(mp.mpf(ETA)*f)**2
    z0 = z(mp.mpf(fc)*mp.mpf('1e-18'))
    neg = viol = 0; worst = 0; rows = []
    for _ in range(ntest):
        n = int(rng.integers(2, 6)); fs = np.sort(fc*np.exp(rng.uniform(np.log(0.05), np.log(4), n)))
        x = [mp.mpf(f)**2 for f in fs]
        V = mp.matrix([[xi**k for xi in x] for k in range(n)]); w = mp.lu_solve(V, mp.matrix([1]+[0]*(n-1)))
        b = 1-sum(w[i]*z(fs[i]) for i in range(n))/z0
        u = (fs/fc)**2; bound = float(np.prod(u/(1+u)))
        neg += b < 0; viol += b > bound; worst = max(worst, float(abs(b))/bound); rows.append((float(fs[0]/fc), float(fs[-1]/fc), n, float(b), bound))
    print(f"{name:55s} f_c {fc:5.2f}  negative bias {100*neg/ntest:5.1f}%  bound violated {100*viol/ntest:5.1f}%  max |b|/bound {worst:9.3g}")
    return dict(name=name, fc=float(fc), frac_neg=neg/ntest, frac_viol=viol/ntest, max_ratio=worst, rows=rows)
gap, g = 252.9/2116, 5.247; out = []
out.append(run('two-level', [[0, 0], [0, gap]], [[0, g], [g, 0]]))
out.append(run('star N-{D,D*}: g2=g, gap2=6.3gap', [[0, 0, 0], [0, gap, 0], [0, 0, 6.3*gap]], [[0, g, g], [g, 0, 0], [g, 0, 0]]))
out.append(run('star N-{D,D*}: g2=2g, gap2=1.5gap', [[0, 0, 0], [0, gap, 0], [0, 0, 1.5*gap]], [[0, g, 2*g], [g, 0, 0], [2*g, 0, 0]]))
out.append(run('star, 4 levels', [[0, 0, 0, 0], [0, gap, 0, 0], [0, 0, 3*gap, 0], [0, 0, 0, 5*gap]], [[0, g, g, 0.5*g], [g, 0, 0, 0], [g, 0, 0, 0], [0.5*g, 0, 0, 0]]))
out.append(run('D-D* coupling g3=0.5g (g2=g, gap2=3gap)', [[0, 0, 0], [0, gap, 0], [0, 0, 3*gap]], [[0, g, g], [g, 0, 0.5*g], [g, 0.5*g, 0]]))
out.append(run('D-D* coupling g3=g (g2=g, gap2=3gap)', [[0, 0, 0], [0, gap, 0], [0, 0, 3*gap]], [[0, g, g], [g, 0, g], [g, g, 0]]))
P = params('00'); mu, q = P['cN'][0]; e2 = P['e2']
out.append(run('two-level, diagonal f^2 terms only (q, e2), no spin', [[0, 0], [0, P['gap']]], [[0, P['g']], [P['g'], 0]], D1=[0, 0], D2=[q, e2]))
out.append(run('measured model, spin-averaged (production)', [[0, 0], [0, P['gap']]], [[0, P['g']], [P['g'], 0]], D1=[mu, 0], D2=[q, e2], spinavg=True))
json.dump(out, open('biastest_mp.json', 'w'), indent=1)
