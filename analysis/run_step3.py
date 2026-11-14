"""Driver: per kappa, full sample + 108 delete-one-bin replicas on the 864 common configurations.
The transition-fit weight (correlated chi2 on t thinned by 2) is re-estimated inside every replica from a delete-one-bin
sub-jackknife of that replica's bins (the step-2 lesson: do not hold the covariance fixed across replicas)."""
import numpy as np, sys, time
from multiprocessing import Pool
from step3 import *

WINDOWS = [(8, 20), (10, 22), (12, 24)]
STRIDE = 1
import os
DWIN = tuple(int(x) for x in os.environ.get('DWIN','12,18').split(','))
TAG = os.environ.get('TAG','')


def chol_weight(S, nblock=8):
    """S: (m, p) sub-jackknife samples, p = nblock*nt (series = spin set x field, t fastest).
    Block-diagonal whitening: correlated in t within each series, uncorrelated between series (the full matrix has
    condition ~1e14 because the fields and spin sets share a common curve; see step-3 notes)."""
    m, p = S.shape; nt = p//nblock; L = np.zeros((p, p))
    for b in range(nblock):
        Z = S[:, b*nt:(b+1)*nt]; d = Z-Z.mean(0); C = (m-1)/m*(d.T@d)
        L[b*nt:(b+1)*nt, b*nt:(b+1)*nt] = np.linalg.cholesky(np.linalg.inv(C)).T
    return L


def run(k):
    t0 = time.time()
    Na, Nb, D0, DXY = load(k); n = len(D0); J = n//BIN
    # bin sums for fast (sub-)replica means of the Delta ratio data
    Dn = DXY[:J*BIN].reshape(J, BIN, *DXY.shape[1:]).sum(1); D0n = D0[:J*BIN].reshape(J, BIN, -1).sum(1)
    totD, tot0 = Dn.sum(0), D0n.sum(0)
    reps = replicas(n)
    out = {key: [] for key in ('mN', 'mD', 'eN', 'beff', 'null', 'dm')}
    for w in WINDOWS: out[f'p_{w[0]}'] = []; out[f'chi2_{w[0]}'] = []; out[f'binf_{w[0]}'] = []
    for fi in (2, 3): out[f'gfield_{fi}'] = []; out[f'chi2field_{fi}'] = []
    for w in WINDOWS: out[f'p_le4_{w[0]}'] = []; out[f'chi2_le4_{w[0]}'] = []; out[f'binf_le4_{w[0]}'] = []
    p_prev = {}
    for r, rows in enumerate(reps):
        drop = [] if r == 0 else [r-1]
        mN = mass_fit((Na[:, 0]), rows, 14, 20)
        mD = mass_fit(D0, rows, *DWIN)
        eN = np.zeros((2, 4))
        for s, S in enumerate((Na, Nb)):
            SD = bp.SetData(S, 14, 20)
            for f in range(4):
                mu, cov = SD.stats(f, rows); sig, W = bp.whiten(cov); eN[s, f] = bp.fit(mu, sig, W, SD.t)[2]
        be, nu, dm = beta_eff(Na, Nb, rows)
        out['mN'].append(mN); out['mD'].append(mD); out['eN'].append(eN); out['beff'].append(be); out['null'].append(nu); out['dm'].append(dm)
        keep_bins = [q for q in range(J) if q not in drop]
        for (t1, t2) in WINDOWS:
            t = np.arange(t1, t2+1, STRIDE)
            R = ((totD-Dn[drop].sum(0))/(tot0-D0n[drop].sum(0)))[:, :, t].ravel()
            sub = np.array([((totD-Dn[drop+[q]].sum(0))/(tot0-D0n[drop+[q]].sum(0)))[:, :, t].ravel() for q in keep_bins])
            Wm = chol_weight(sub)
            Rr = R.reshape(2, 4, -1)
            if r == 0:
                best = None
                for g0 in (3., 5., 8., 15.):
                    p, c = fit_delta(Rr, Wm, t.astype(float), mN, mD, eN, np.r_[g0, np.ones(4), np.zeros(4)])
                    if best is None or c < best[1]: best = (p, c)
                p, c = best
                # spin-pairing check: swapped neutron sets must fit worse
                ps, cs = fit_delta(Rr, Wm, t.astype(float), mN, mD, eN[::-1], p)
                print(k, (t1, t2), 'chi2', round(c, 2), 'swapped', round(cs, 2), flush=True)
            else:
                p, c = fit_delta(Rr, Wm, t.astype(float), mN, mD, eN, p_prev[t1])
            p_prev[t1] = p if r == 0 else p_prev[t1]
            tt = np.arange(TMAX_EFF).astype(float)
            out[f'p_{t1}'].append(p); out[f'chi2_{t1}'].append(c)
            out[f'binf_{t1}'].append(correction(dm, mN, mD, abs(p[0]), eN, p[5:9], tt))
            # coupling from f = 1, 2, 4 only (central value from 2026-11-07; f = 8 excluded as in O6)
            p4, c4 = fit_delta_sel(Rr, Wm, t.astype(float), mN, mD, eN, p)
            out[f'p_le4_{t1}'].append(p4); out[f'chi2_le4_{t1}'].append(c4)
            out[f'binf_le4_{t1}'].append(correction(dm, mN, mD, abs(p4[0]), eN, p4[5:9], tt))
            if t1 == 12:   # single-field determinations of g (field-independence test of the two-level picture)
                for fi in (2, 3):
                    blk = [fi, 4+fi]; nt = len(t)
                    idx = np.concatenate([np.arange(b*nt, (b+1)*nt) for b in blk])
                    Wf = Wm[np.ix_(idx, idx)]; Rf = Rr[:, fi]
                    def res(q, fi=fi):
                        pp = p.copy(); pp[0] = q[0]; pp[1+fi] = q[1]; pp[5+fi] = q[2]
                        return Wf@delta_model(pp, t.astype(float), mN, mD, eN)[:, fi].ravel()-Wf@Rf.ravel()
                    q = least_squares(res, [p[0], p[1+fi], p[5+fi]], method='lm', xtol=1e-12, ftol=1e-12)
                    out[f'gfield_{fi}'].append(abs(q.x[0])); out[f'chi2field_{fi}'].append(float(q.fun@q.fun))
    res = {key: np.array(v) for key, v in out.items()}
    res['ndata'] = np.array(8*len(np.arange(WINDOWS[0][0], WINDOWS[0][1]+1, STRIDE)))
    np.savez(f'step3{TAG}_k{k}.npz', **res)
    print(k, 'done', round(time.time()-t0), 's', flush=True)


if __name__ == '__main__':
    ks = sys.argv[1:] or KAP
    with Pool(2) as pool: pool.map(run, ks, chunksize=1)
