"""The step-1..3 estimators as functions of the four arrays (Na, Nb, D0, DXY) on 864 configs, 108 bins of 8.
Returns {name: (value, jackknife se)} plus diagnostics. Identical numerics to run_step3.py / analyze_step3.py / beta_pipe."""
import numpy as np
from scipy.optimize import least_squares
from step3 import (bp, BIN, mass_fit, beta_eff, fit_delta, fit_delta_sel, correction, replicas, TMAX_EFF, K)
from run_step3 import chol_weight

J = 108
def se(v): v = np.asarray(v); return float(np.sqrt((J-1)/J*np.sum((v-v.mean(0))**2, 0)))


def cfit_const(Y):
    R = Y[1:]; d = R-R.mean(0); Ci = np.linalg.inv((J-1)/J*(d.T@d)); w = Ci.sum(1)/Ci.sum()
    return float(Y[0]@w), se(R@w)


def efit(Y, gap, t):
    R = Y[1:]; d = R-R.mean(0); Ci = np.linalg.inv((J-1)/J*(d.T@d))
    def one(y, gp):
        X = np.c_[np.ones(len(t)), -np.exp(-gp*t)]; return np.linalg.solve(X.T@Ci@X, X.T@Ci@y)
    p0 = one(Y[0], gap[0]); pr = np.array([one(Y[j+1], gap[j+1]) for j in range(J)])
    return float(p0[0]), se(pr[:, 0])


def estimators(Na, Nb, D0, DXY, dwins=((12, 18), (14, 20)), twin=(12, 24)):
    n = len(D0); reps = replicas(n)
    out = {}
    # production O6 14:20 (Stage 3/4 joint correlated fit, covariance re-estimated per replica)
    Sa = bp.SetData(Na, 14, 20); Sb = bp.SetData(Nb, 14, 20)
    zf, zj = bp.analysis(Sa, Sb, np.arange(n)); s = bp.summarize(zf, zj)
    out['production'] = (float(s['beta_O6']), float(s['se_O6']))
    # step-3 chain
    Dn = DXY[:J*BIN].reshape(J, BIN, *DXY.shape[1:]).sum(1); D0n = D0[:J*BIN].reshape(J, BIN, -1).sum(1); totD, tot0 = Dn.sum(0), D0n.sum(0)
    t = np.arange(twin[0], twin[1]+1); tt = np.arange(TMAX_EFF).astype(float)
    acc = {dw: dict(binf=[], gap=[], g=[], binf4=[], g4=[]) for dw in dwins}; p_prev = {}
    for r, rows in enumerate(reps):
        drop = [] if r == 0 else [r-1]
        mN = mass_fit(Na[:, 0], rows, 14, 20)
        eN = np.zeros((2, 4))
        for si, S in enumerate((Sa, Sb)):
            for f in range(4):
                mu, cov = S.stats(f, rows); sig, W = bp.whiten(cov); eN[si, f] = bp.fit(mu, sig, W, S.t)[2]
        be, nu, dm = beta_eff(Na, Nb, rows)
        R = ((totD-Dn[drop].sum(0))/(tot0-D0n[drop].sum(0)))[:, :, t]
        sub = np.array([((totD-Dn[drop+[q]].sum(0))/(tot0-D0n[drop+[q]].sum(0)))[:, :, t].ravel() for q in range(J) if q not in drop])
        Wm = chol_weight(sub)
        if r == 0: beff_all = [be]
        else: beff_all.append(be)
        for dw in dwins:
            mD = mass_fit(D0, rows, *dw)
            if r == 0:
                best = None
                for g0 in (3., 5., 8.):
                    p, c = fit_delta(R, Wm, t.astype(float), mN, mD, eN, np.r_[g0, np.ones(4), np.zeros(4)])
                    if best is None or c < best[1]: best = (p, c)
                p = best[0]; p_prev[dw] = p
            else:
                p, c = fit_delta(R, Wm, t.astype(float), mN, mD, eN, p_prev[dw])
            acc[dw]['binf'].append(correction(dm, mN, mD, abs(p[0]), eN, p[5:9], tt))
            acc[dw]['gap'].append(mD-mN); acc[dw]['g'].append(abs(p[0]))
            p4, _ = fit_delta_sel(R, Wm, t.astype(float), mN, mD, eN, p)
            acc[dw]['binf4'].append(correction(dm, mN, mD, abs(p4[0]), eN, p4[5:9], tt)); acc[dw]['g4'].append(abs(p4[0]))
    beff_all = np.array(beff_all)
    for dw in dwins:
        bi = np.array(acc[dw]['binf']); gap = np.array(acc[dw]['gap']); g = np.array(acc[dw]['g'])
        tag = f'D{dw[0]}_{dw[1]}'
        out[f'corr14_{tag}'] = cfit_const(bi[:, 14:21])
        out[f'corr8_{tag}'] = cfit_const(bi[:, 8:21])
        bi4 = np.array(acc[dw]['binf4']); g4 = np.array(acc[dw]['g4'])
        out[f'corrle4_{tag}'] = cfit_const(bi4[:, 14:21]); out[f'g4_{tag}'] = (float(g4[0]), se(g4[1:]))
        out[f'corrle4_r1620_{tag}'] = cfit_const(bi4[:, 16:21]); out[f'corrle4_r1418_{tag}'] = cfit_const(bi4[:, 14:19])
        bpara = abs(K)*g**2/gap
        out[f'beta_para_{tag}'] = (float(bpara[0]), se(bpara[1:])); out[f'gap_{tag}'] = (float(gap[0]), se(gap[1:])); out[f'g_{tag}'] = (float(g[0]), se(g[1:]))
        if dw == dwins[0]:
            tf = np.arange(10, 21).astype(float)
            out['nfree10_'+tag] = efit(beff_all[:, 10:21], gap, tf)
    return out
