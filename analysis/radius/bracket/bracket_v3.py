"""Stieltjes-constrained bracket on z(0), production inputs (draft10, referee round 5).
Same LP as radius/bracket/bracket.py; input = the Delta-corrected z_f of the production analysis:
coupling from f=1,2,4 (p_le4_12: transition window 12:24), Delta window 14:20, exact two-level correction per set and field,
z_f averaged over t=14..20. f_min is scanned, including each mass's spin-split radius lowered by 2 sigma (6.4 and 4.8)."""
import numpy as np, json, sys, os
from scipy.optimize import linprog
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", ".."))
from step3 import two_level, diag_from_lowest, ETA, F
import beta_pipe as bp
K = bp.K; W6 = bp.W6; X = np.array([1, 4, 16, 64.])
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..")  # beta3/ holds step3_v3_D14_20_k*.npz
def zcorr(dm, mN, mD, g, eN, eps, t):
    corr = np.zeros((2, 4, len(t)))
    for s_ in range(2):
        for i in range(4):
            w = g*ETA*F[i]; Dd = mD+eps[i]
            Em, Ep, s2 = two_level(diag_from_lowest(mN+eN[s_, i], Dd, w), Dd, w); D = Ep-Em
            corr[s_, i] = np.log((1-s2+s2*np.exp(-D*t))/(1-s2+s2*np.exp(-D*(t+1))))
    return (dm-corr).mean(0)/(ETA*F[:, None])**2
def lp(y, e, Smin):
    S = Smin*np.geomspace(1, 1e7, 900)
    A = np.hstack([1/(S[None, :]+X[:, None]), np.ones((4, 1)), -np.ones((4, 1))])
    obj = np.r_[1/S, 1.0, -1.0]; Aub = np.vstack([A, -A]); bub = np.r_[y+e, -(y-e)]
    lo = linprog(obj, A_ub=Aub, b_ub=bub, bounds=(0, None), method='highs'); hi = linprog(-obj, A_ub=Aub, b_ub=bub, bounds=(0, None), method='highs')
    if lo.status != 0 or hi.status != 0: return np.nan, np.nan
    return lo.fun, -hi.fun
FMIN = {'00': (8.35, 7.78, 6.4, 4.0), '05': (8.35, 6.0, 4.8, 4.0)}
res = {}; tt = np.arange(26.)
for k, mpi in (('00', 338), ('05', 693)):
    d = np.load(os.path.join(DATA, f'step3_v3_D14_20_k{k}.npz')); n = len(d['mN']); p = d['p_le4_12']
    Z = np.array([zcorr(d['dm'][r], d['mN'][r], d['mD'][r], abs(p[r, 0]), d['eN'][r], p[r, 5:9], tt) for r in range(n)])
    zc = Z[:, :, 14:21].mean(2); zf, zj = zc[0], zc[1:]; y = -zf; yj = -zj; J = len(yj)
    sd = np.r_[0, [np.sqrt((J-1)/J*np.sum(((yj[:, i]-yj[:, 0])-(yj[:, i]-yj[:, 0]).mean())**2)) for i in (1, 2, 3)]]
    o6 = K*(W6@zf); o6j = zj@W6*K; o6e = np.sqrt((J-1)/J*np.sum((o6j-o6j.mean())**2))
    print(f'== {mpi} MeV: O6 on t-averaged corrected z_f = {o6:.4f}({o6e:.3f}); binf_le4_12 cfit check 14:20 mean = {d["binf_le4_12"][0,14:21].mean():.4f}')
    for kk in (0, 1, 2):
        for fmin in FMIN[k]:
            lo, hi = lp(y, kk*sd, fmin**2)
            key = f'{k}|{kk}|{fmin}'
            if not np.isfinite(lo): res[key] = None; print(f'   k={kk} f_min={fmin}: infeasible'); continue
            bl, bh = abs(K)*lo, abs(K)*hi
            reps = np.array([lp(yj[r], kk*sd, fmin**2) for r in range(J)]); feas = float(np.isfinite(reps[:, 0]).mean())
            inside = bl-1e-9 <= o6 <= bh+1e-9; dist = 0.0 if inside else min(abs(o6-bl), abs(o6-bh))
            res[key] = dict(lo=bl, hi=bh, width=bh-bl, o6=o6, o6_se=o6e, o6_inside=bool(inside), o6_outside_by=dist, centre_minus_o6=(bl+bh)/2-o6, feasible=feas)
            print(f'   k={kk} f_min={fmin:5.2f}: [{bl:.4f}, {bh:.4f}] width {bh-bl:.4f}  O6 {"inside" if inside else f"outside by {dist:.4f}"}  centre-O6 {(bl+bh)/2-o6:+.4f}  feasible {100*feas:.0f}%')
json.dump(res, open(os.path.join(here, 'bracket_v3.json'), 'w'), indent=1)
