"""Jackknife error of the radius of convergence. Replica 0 = full sample, 1..J = delete-one-bin (J=108, bins of 8),
exactly the step-3 v2 replicas, so g, gap, eN, eps are propagated jointly. Systematics: Delta mass window (12:18 vs 14:20)
and transition-fit window (p_12 vs p_10)."""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, sys, json
sys.path.insert(0, P2ROOT)
from step3 import diag_from_lowest, ETA, F, KAP, MPI
EB = 3*ETA*2.116**2
def pars(s, r, pk):
    p = s[pk][r]; g = abs(p[0]); mN, mD = float(s['mN'][r]), float(s['mD'][r]); eN = s['eN'][r]; eps = p[5:9]
    dN = np.array([[diag_from_lowest(mN+eN[si, i], mD+eps[i], g*ETA*F[i])-mN for i in range(4)] for si in range(2)])
    A = np.c_[F, F**2]; cN = np.array([np.linalg.lstsq(A, dN[si], rcond=None)[0] for si in range(2)])
    mu = 0.5*(cN[0, 0]-cN[1, 0]); cN[0, 0], cN[1, 0] = mu, -mu
    e2 = np.linalg.lstsq((F**2)[:, None], eps, rcond=None)[0][0]
    return g, mD-mN, cN, e2
def radius(g, gap, cN, e2):
    rad = []
    for si in range(2):
        mu, q = cN[si]; a = [(e2-q)/2, -mu/2, gap/2]
        rad.append(np.min(np.abs(np.roots(np.polyadd(np.polymul(a, a), [(g*ETA)**2, 0, 0])))))
    return gap/(2*g*ETA), min(rad)
def jk(v):
    v = np.asarray(v); r = v[1:]; J = len(r); return float(np.sqrt((J-1)/J*np.sum((r-r.mean(0))**2, 0)))
out = []
for k in KAP:
    res = dict(k=k, mpi=MPI[k])
    for lab, tag, pk in (('base', '', 'p_12'), ('D14_20', '_D14_20', 'p_12'), ('trans10', '', 'p_10')):
        s = np.load(f'{P2ROOT}/step3{tag}_k{k}.npz'); n = len(s['mN'])
        R = np.array([(*radius(*pars(s, r, pk)), *pars(s, r, pk)[:2]) for r in range(n)])   # fc_pure, fc_full, g, gap
        fp, ff, g, gap = R.T
        # error decomposition for the pure radius: vary g only / gap only (log-derivative, linearised)
        res[lab] = dict(fc_pure=float(fp[0]), fc_pure_se=jk(fp), fc_full=float(ff[0]), fc_full_se=jk(ff),
                        g=float(g[0]), g_se=jk(g), gap_MeV=float(gap[0]*2116), gap_se_MeV=jk(gap)*2116,
                        rel_se_g=jk(g)/g[0], rel_se_gap=jk(gap)/gap[0], corr_g_gap=float(np.corrcoef(g[1:], gap[1:])[0, 1]),
                        u8=float((8/ff[0])**2), u8_se=jk((8/ff)**2), sig_8B_inside=float((ff[0]-8)/jk(ff)),
                        eBc_full=float(ff[0]*EB), eBc_full_se=jk(ff)*EB)
    b = res['base']; sysd = max(abs(res[x]['fc_full']-b['fc_full']) for x in ('D14_20', 'trans10')); res['sys_full'] = sysd
    out.append(res)
    print(f"{MPI[k]:6.1f}  f_c full {b['fc_full']:.2f}({100*b['fc_full_se']:.0f}) [sys {sysd:.2f}; D14:20 {res['D14_20']['fc_full']:.2f}, trans10 {res['trans10']['fc_full']:.2f}]"
          f"  pure {b['fc_pure']:.2f}({100*b['fc_pure_se']:.0f})  eB_c {b['eBc_full']:.3f}({1000*b['eBc_full_se']:.0f})  g {b['g']:.3f}({1000*b['g_se']:.0f}) gap {b['gap_MeV']:.1f}({b['gap_se_MeV']:.1f}) MeV"
          f"  rel g {100*b['rel_se_g']:.1f}% gap {100*b['rel_se_gap']:.1f}% corr {b['corr_g_gap']:+.2f}  u8 {b['u8']:.2f}({100*b['u8_se']:.0f})  (f_c-8)/se {b['sig_8B_inside']:+.1f}")
json.dump(out, open('radius_jk.json', 'w'), indent=1)
