"""Machine-readable specification of the eleven models of App. G (paper 2), rebuilt from the definitions in
radius/three/biastest_mp.py (models 1-6) and biastest_even.py (models 7-11), with each model's radius recomputed by ep.radius
and compared with the stored f_c. Units: lattice units; H(f) = H0 + eta*f*M + diag(D1)*f + diag(D2)*f^2, eta = 0.001364.
Level 0 is the neutron. z(f) = field-even ground-state energy / (eta f)^2."""
import json, sys, os, numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, '..', '..'))
from ep import radius
import step3
P0 = None
def params00(path):
    s = np.load(path); p = s['p_12'][0]; g = abs(p[0]); mN, mD = float(s['mN'][0]), float(s['mD'][0]); eN = s['eN'][0]; eps = p[5:9]
    F, ETA = step3.F, step3.ETA
    dN = np.array([[step3.diag_from_lowest(mN+eN[si, i], mD+eps[i], g*ETA*F[i]) - mN for i in range(4)] for si in range(2)])
    A = np.c_[F, F**2]; cN = np.array([np.linalg.lstsq(A, dN[si], rcond=None)[0] for si in range(2)])
    mu = 0.5*(cN[0, 0]-cN[1, 0]); q = cN[0, 1]
    e2 = np.linalg.lstsq((F**2)[:, None], eps, rcond=None)[0][0]
    return dict(g=float(g), gap=float(mD-mN), mu=float(mu), q=float(q), e2=float(e2))
P = params00(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, '..', '..', 'step3_k00.npz'))
gap, g = 252.9/2116, 5.247
M = []
def add(name, family, H0, Mx, D1=None, D2=None, spinavg=False, script='biastest_mp.py'):
    M.append(dict(id=len(M)+1, name=name, family=family, H0=H0, M=Mx, D1=D1, D2=D2, spin_average=spinavg, script=script))
add('two-level', 'two-level', [[0, 0], [0, gap]], [[0, g], [g, 0]])
add('star: second level 6.3 gap, coupling g', 'star', [[0, 0, 0], [0, gap, 0], [0, 0, 6.3*gap]], [[0, g, g], [g, 0, 0], [g, 0, 0]])
add('star: second level 1.5 gap, coupling 2g', 'star', [[0, 0, 0], [0, gap, 0], [0, 0, 1.5*gap]], [[0, g, 2*g], [g, 0, 0], [2*g, 0, 0]])
add('star: neutron + three levels at gap, 3 gap, 5 gap; couplings g, g, g/2', 'star', [[0, 0, 0, 0], [0, gap, 0, 0], [0, 0, 3*gap, 0], [0, 0, 0, 5*gap]], [[0, g, g, 0.5*g], [g, 0, 0, 0], [g, 0, 0, 0], [0.5*g, 0, 0, 0]])
add('two-level with diagonal f^2 terms (fitted, 338 MeV, Delta window 12:18)', 'two-level+diag', [[0, 0], [0, P['gap']]], [[0, P['g']], [P['g'], 0]], D1=[0, 0], D2=[P['q'], P['e2']])
add('measured model: spin splitting +-mu f, diagonal f^2 terms, averaged over spin sets (fitted, 338 MeV, window 12:18)', 'measured', [[0, 0], [0, P['gap']]], [[0, P['g']], [P['g'], 0]], D1=[P['mu'], 0], D2=[P['q'], P['e2']], spinavg=True)
for g3r, gr, g2r in ((0.5, 3, 1), (1, 3, 1), (1, 1.5, 2), (1, 6.3, 1), (2, 3, 1)):
    add(f'loop: second level {gr} gap, N-coupling {g2r}g, Delta-coupling {g3r}g', 'loop', [[0, 0, 0], [0, gap, 0], [0, 0, gr*gap]], [[0, g, g2r*g], [g, 0, g3r*g], [g2r*g, g3r*g, 0]], script='biastest_even.py')
stored = {r['name']: r for f in ('biastest_mp.json', 'biastest_even.json') for r in json.load(open(os.path.join(here, f)))}
order = ['two-level', 'star N-{D,D*}: g2=g, gap2=6.3gap', 'star N-{D,D*}: g2=2g, gap2=1.5gap', 'star, 4 levels', 'two-level, diagonal f^2 terms only (q, e2), no spin', 'measured model, spin-averaged (production)'] + [f'loop N-D-D*: g2={a}g g3={b}g gap2={c}gap' for b, c, a in ((0.5, 3, 1), (1, 3, 1), (1, 1.5, 2), (1, 6.3, 1), (2, 3, 1))]
for m, key in zip(M, order):
    fc = radius(m['H0'], m['M'], m['D1'], m['D2'])[0]
    if m['spin_average']: fc = min(fc, radius(m['H0'], m['M'], [-d for d in m['D1']], m['D2'])[0])
    st = stored[key]
    m.update(stored_name=key, f_c=float(abs(fc)), f_c_stored=st['fc'], frac_negative_bias=st['frac_neg'], frac_bound_violated=st['frac_viol'], max_ratio_to_bound=st['max_ratio'])
    print(f"{m['id']:2d} {m['family']:15s} f_c {abs(fc):.3f} (stored {st['fc']:.3f})  neg {st['frac_neg']:.2f}  viol {st['frac_viol']:.2f}  max ratio {st['max_ratio']:.2f}")
spec = dict(description=__doc__, eta=0.001364, gap_lattice=gap, g=g, fitted_338MeV_window_12_18=P,
            node_sampling=dict(n_sets=300, n_fields='uniform integer in [2,5]', fields='log-uniform in [0.05 f_c, 4 f_c]', seeds={'biastest_mp.py': 11, 'biastest_even.py': 13}),
            precision='mpmath, 50 significant digits; E0 = lowest eigenvalue (mp.eigsy); z(0) at f = 1e-18 f_c',
            weights='exact Lagrange weights at x = 0 for the drawn x_i = f_i^2', criterion='|b| <= prod_i u_i/(1+u_i), u_i = (f_i/f_c)^2',
            radius_method=('nearest exceptional point on the ground-state sheet: roots of the discriminant of det(H(f)-E) in f, '
                           'from FFT sampling on |f| = 10 and Newton polishing; each root kept only if continuing E0 along the ray s*f_star, s in [0,1], '
                           'ends on one of the two coalescing eigenvalues (4000 steps); f_c = smallest |f_star| kept (ep.py)'),
            excluded='two loop models evaluated on E0(+f) without the field-even average (stored in biastest_mp.json as "D-D* coupling ..."); their field-odd part violates the bound and does not describe the field-even shift',
            models=M)
json.dump(spec, open(os.path.join(here, 'appG_models.json'), 'w'), indent=1)
