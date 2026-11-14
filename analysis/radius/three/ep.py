"""Exceptional points of H(f) = H0 + eta f M (+ optional diagonal f, f^2 terms) and the radius of convergence of the
ground-state energy E0(f). EPs = roots in f of the discriminant (in E) of det(H(f) - E). An EP limits the Taylor series of
E0 only if it lies on E0's principal sheet: we continue E0 along the ray s*f_star, s in [0, 1), and keep the EP only if the
continued ground state is one of the coalescing pair at s -> 1. Radius = min |f_star| over kept EPs."""
import numpy as np
ETA = 0.001364
def Hnum(f, H0, M, D1=None, D2=None):
    H = np.array(H0, complex) + ETA*f*np.array(M, complex)
    if D1 is not None: H += np.diag(np.array(D1)*f)
    if D2 is not None: H += np.diag(np.array(D2)*f*f)
    return H
def ep_candidates(H0, M, D1=None, D2=None, R=10.0):
    """discriminant disc(f) = prod_{i<j} (l_i - l_j)^2 is a polynomial in f of degree <= n(n-1)*d; sample it on |f| = R,
    get coefficients by FFT, return its roots."""
    n = len(H0); d = 2 if D2 is not None else 1; D = n*(n-1)*d; N = 8*D
    th = 2*np.pi*np.arange(N)/N; vals = np.empty(N, complex)
    for k, t in enumerate(th):
        l = np.linalg.eigvals(Hnum(R*np.exp(1j*t), H0, M, D1, D2)); p = 1
        for i in range(n):
            for j in range(i+1, n): p *= (l[i]-l[j])**2
        vals[k] = p
    c = np.fft.fft(vals)/N                      # c[k] = a_k R^k
    a = c[:D+1]/R**np.arange(D+1)
    a = a[:np.max(np.nonzero(np.abs(c[:D+1]) > 1e-12*np.max(np.abs(c[:D+1]))))+1]
    r = np.roots(a[::-1])
    # polish each root by Newton on the discriminant evaluated through eigenvalues
    def disc(f):
        l = np.linalg.eigvals(Hnum(f, H0, M, D1, D2)); p = 1
        for i in range(n):
            for j in range(i+1, n): p *= (l[i]-l[j])**2
        return p
    out = []
    for z in r:
        for _ in range(30):
            h = 1e-6*(1+abs(z)); dz = disc(z)/((disc(z+h)-disc(z-h))/(2*h))
            z = z-dz
            if abs(dz) < 1e-12*(1+abs(z)): break
        out.append(z)
    out = np.array(out); return out[np.abs(out) > 1e-9]
def on_ground_sheet(fstar, H0, M, D1=None, D2=None, nstep=4000, tol=None):
    """continue E0 along f = s*fstar; return True if E0 is one of the two eigenvalues that coalesce at fstar."""
    E = np.sort(np.linalg.eigvalsh(np.array(H0, float)))
    cur = E[0]
    for s in np.linspace(0, 1, nstep+1)[1:]:
        ev = np.linalg.eigvals(Hnum(s*fstar, H0, M, D1, D2))
        cur = ev[np.argmin(np.abs(ev-cur))]
    ev = np.linalg.eigvals(Hnum(fstar, H0, M, D1, D2))
    # coalescing pair = the two closest eigenvalues at fstar
    d = np.abs(ev[:, None]-ev[None, :]) + np.eye(len(ev))*1e9
    i, j = np.unravel_index(np.argmin(d), d.shape); pair = (ev[i]+ev[j])/2
    scale = np.max(np.abs(ev))+1e-12
    return abs(cur-pair) < 1e-3*scale + 5*abs(ev[i]-ev[j]), cur, ev
def radius(H0, M, D1=None, D2=None, verbose=False):
    cands = sorted(ep_candidates(H0, M, D1, D2), key=abs)
    kept, rejected = [], []
    for c in cands:
        ok = on_ground_sheet(c, H0, M, D1, D2)[0]
        (kept if ok else rejected).append(c)
        if ok and len(kept) >= 2: break
    if verbose: print('kept', np.round(kept, 3), 'rejected(closer)', np.round([r for r in rejected if abs(r) < abs(kept[0])], 3) if kept else rejected)
    return (min(abs(k) for k in kept) if kept else np.inf), kept, rejected
if __name__ == '__main__':
    gap, g = 252.9/2116, 5.247
    r, k, _ = radius([[0, 0], [0, gap]], [[0, g], [g, 0]], verbose=True)
    print('two-level check: numeric', r, ' analytic', gap/(2*g*ETA))
