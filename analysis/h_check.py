#!/usr/bin/env python3
"""Paper 2 check (from Paper 5, Step 3c): does an off-diagonal B^2 transition term (h) change the N-Delta coupling g and
the corrected neutron beta?  In Sigma0-Lambda (paper 5) omitting it failed closure and biased g upward.
Paper 2 central transition fit, unchanged (step3.py / run_step3.py): Delta0 spin-aligned ratios X, Y paired with neutron
sets a, b; 864 common configurations, 108 bins of 8; mN 14:20, mD 14:20 (central D14_20), eN per set and field from the
production fit 14:20; transition window 12:24, f <= 4 (p_le4_12); weight re-estimated per replica by sub-jackknife.
Variants (all else identical):
  V0  paper 2 model, w = g eta f                     [step3.fit_delta_sel, unchanged: must reproduce paper 2's g]
  V1  w_s = sgn_s g x + h x^2                         (transition B^2 term; set-even)
  V2  V1 + Delta0 Zeeman term sgn_s muD x on the Delta diagonal
  V3  V2 + sgn_s g3 x^3 in w (B^3 transition term)
beta impact: paper 2's correction() generalised to set-dependent w_s and Delta diagonal, beta_inf(t) averaged over
t = 14..20 (the window of paper 2's constant fit); shifts V1-V0 etc. with the paired jackknife.
Run from the work directory (run_all.sh stage 4b), where data/ holds the input arrays.
Usage: python3 h_check.py [out_dir, default .] [kappa indices, default 00 05]   -> h_check_k00.npz, h_check_k05.npz"""
import os, sys, json, time, numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
P2 = os.environ.get('PAPER2_ROOT') or os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else '.'); KS = sys.argv[2:] or ['00', '05']
sys.path.insert(0, P2); os.chdir(P2)                      # step3.load reads data/... relative to the work directory
import step3 as s3, beta_pipe as bp
from run_step3 import chol_weight
ETA, F, K, W6 = s3.ETA, s3.F, s3.K, s3.W6; SG = (1., -1.); TT = np.arange(26.)


def lv(p, mN, mD, eN, s, i, var):
    g, eps = p[0], p[5:9]; h = p[9] if var >= 1 else 0.; muD = p[10] if var >= 2 else 0.; g3 = p[11] if var >= 3 else 0.
    x = ETA*F[i]; w = SG[s]*(g*x+g3*x**3)+h*x**2; D = mD+eps[i]+SG[s]*muD*x
    return s3.two_level(s3.diag_from_lowest(mN+eN[s, i], D, w), D, w)


def model(p, t, mN, mD, eN, var):
    out = np.empty((2, 4, len(t)))
    for s in range(2):
        for i in range(4):
            Em, Ep, s2 = lv(p, mN, mD, eN, s, i, var); out[s, i] = p[1+i]*((1-s2)*np.exp(-(Ep-mD)*t)+s2*np.exp(-(Em-mD)*t))
    return out


def fit(R, Wm, t, mN, mD, eN, p0, var, fsel=(0, 1, 2)):
    nt = len(t); idx = np.concatenate([np.arange((s*4+f)*nt, (s*4+f+1)*nt) for s in range(2) for f in fsel])
    Ws = Wm[np.ix_(idx, idx)]; Rs = R.ravel()[idx]
    free = [0]+[1+f for f in fsel]+[5+f for f in fsel]+[9, 10, 11][:var]
    def res(q):
        p = np.array(p0, float).copy(); p[free] = q; return Ws@(model(p, t, mN, mD, eN, var).ravel()[idx]-Rs)
    s_ = least_squares(res, np.array(p0, float)[free], method='lm', max_nfev=20000, xtol=1e-12, ftol=1e-12)
    p = np.array(p0, float).copy(); p[free] = s_.x; return p, float(s_.fun@s_.fun)


def correction(dm, p, mN, mD, eN, var):
    corr = np.zeros((2, 4, len(TT)))
    for s in range(2):
        for i in range(4):
            Em, Ep, s2 = lv(p, mN, mD, eN, s, i, var); D = Ep-Em
            corr[s, i] = np.log((1-s2+s2*np.exp(-D*TT))/(1-s2+s2*np.exp(-D*(TT+1))))
    z = (dm-corr).mean(0)/(ETA*F[:, None])**2
    return K*(W6@z)


def run(k):
    t0 = time.time(); Na, Nb, D0, DXY = s3.load(k); n = len(D0); J = n//s3.BIN
    Dn = DXY[:J*s3.BIN].reshape(J, s3.BIN, *DXY.shape[1:]).sum(1); D0n = D0[:J*s3.BIN].reshape(J, s3.BIN, -1).sum(1); totD, tot0 = Dn.sum(0), D0n.sum(0)
    ti = np.arange(12, 25); t = ti.astype(float); out = {}; add = lambda a, b: out.setdefault(a, []).append(b); prev = {}
    for r, rows in enumerate(s3.replicas(n)):
        drop = [] if r == 0 else [r-1]
        mN = s3.mass_fit(Na[:, 0], rows, 14, 20); mD = s3.mass_fit(D0, rows, 14, 20); eN = np.zeros((2, 4))
        for s, S in enumerate((Na, Nb)):
            SD = bp.SetData(S, 14, 20)
            for f in range(4):
                mu, cov = SD.stats(f, rows); sig, W = bp.whiten(cov); eN[s, f] = bp.fit(mu, sig, W, SD.t)[2]
        _, _, dm = s3.beta_eff(Na, Nb, rows)
        R = ((totD-Dn[drop].sum(0))/(tot0-D0n[drop].sum(0)))[:, :, ti]
        Wm = chol_weight(np.array([((totD-Dn[drop+[q]].sum(0))/(tot0-D0n[drop+[q]].sum(0)))[:, :, ti].ravel() for q in range(J) if q not in drop]))
        if r == 0:                                       # V0: paper 2's own start grid and function
            best = min((s3.fit_delta(R, Wm, t, mN, mD, eN, np.r_[g0, np.ones(4), np.zeros(4)]) for g0 in (3., 5., 8., 15.)), key=lambda z: z[1])
            p0v, c0 = s3.fit_delta_sel(R, Wm, t, mN, mD, eN, best[0]); prev[0] = p0v
        else:
            p0v, c0 = s3.fit_delta_sel(R, Wm, t, mN, mD, eN, prev[0])
        p0v = p0v.copy(); p0v[0] = abs(p0v[0])
        add('g_V0', p0v[0]); add('chi2_V0', c0); add('binf_V0', correction(dm, np.r_[p0v, 0., 0., 0.], mN, mD, eN, 0)[14:21].mean())
        add('binf_V0_paper2fn', s3.correction(dm, mN, mD, p0v[0], eN, p0v[5:9], TT)[14:21].mean())
        for var in (1, 2, 3):
            if r == 0:
                pp, c = min((fit(R, Wm, t, mN, mD, eN, np.r_[p0v[:9], h0, 0., 0.], var) for h0 in (0., 100., -100., 400., -400.)), key=lambda z: z[1]); prev[var] = pp
            else:
                pp, c = fit(R, Wm, t, mN, mD, eN, prev[var], var)
            sg = np.sign(pp[0]); add(f'g_V{var}', abs(pp[0])); add(f'h_V{var}', sg*pp[9]); add(f'chi2_V{var}', c)
            add(f'muD_V{var}', pp[10]); add(f'g3_V{var}', sg*pp[11]); add(f'binf_V{var}', correction(dm, pp, mN, mD, eN, var)[14:21].mean())
        if r == 0: print(k, 'replica 0:', {a: round(float(b[0]), 4) for a, b in out.items()}, flush=True)
    np.savez(os.path.join(OUT, f'h_check_k{k}.npz'), **{a: np.array(b) for a, b in out.items()})
    print(k, 'done', round(time.time()-t0), 's', flush=True)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    with Pool(len(KS)) as pool: pool.map(run, KS)
