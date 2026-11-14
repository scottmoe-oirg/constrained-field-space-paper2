"""Step 5 v3: budget for the bias-corrected neutron beta_M (draft03 framing).
Central: transition fit on f<=4 (p_le4_12, window 12:24), Delta mass 14:20, constant fit 14:20, plus the mock bias correction.
Inputs: step3_v3{tag}_k*.npz, mocks_v3_{k}_{S}.json. Output: step5_v3.json, step5_v3_mocks.csv."""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, json, glob, sys
import pandas as pd
sys.path.insert(0, P2ROOT); sys.path.insert(0, P2ROOT+'/radius')
from step3 import KAP, MPI, ETA, F
from radius_jk import radius, diag_from_lowest
J = 108
K = 0.013151
def se(v): v = np.asarray(v); return float(np.sqrt((J-1)/J*np.sum((v-v.mean(0))**2, 0)))
def cconst(Y):
    R = Y[1:]; d = R-R.mean(0); Ci = np.linalg.inv((J-1)/J*(d.T@d)); w = Ci.sum(1)/Ci.sum()
    return float(Y[0]@w), se(R@w)
def ld(tag, k): return np.load(f'{P2ROOT}/step3_v3{tag}_k{k}.npz')

# ---------------- mocks ----------------
MK = {'00': 337.7, '04': 444.3, '05': 693.0}
EST = ['production', 'corrle4_D14_20', 'corrle4_D12_18', 'corr14_D14_20']
mrows = []
for k in MK:
    for S in ('S1', 'S2', 'S3'):
        fs = glob.glob(f'{P2ROOT}/mocks_v3_{k}_{S}.json')
        if not fs: continue
        M = [m for m in json.load(open(fs[0])) if 'error' not in m]; tr = M[0]['truth']
        for e in EST:
            v = np.array([m[e][0] for m in M]); s = np.array([m[e][1] for m in M])
            mrows.append(dict(k=k, mpi=MK[k], scen=S, est=e, n=len(M), truth=tr, bias=v.mean()-tr, bias_se=v.std(ddof=1)/np.sqrt(len(M)),
                              sd=v.std(ddof=1), med_se=np.median(s), sd_over_se=v.std(ddof=1)/np.median(s),
                              cov68=float((np.abs(v-tr) < s).mean()), cov95=float((np.abs(v-tr) < 1.96*s).mean())))
        for q, tq in (('g4_D14_20', 'g_true'), ('gap_D14_20', 'gap_true')):
            v = np.array([m[q][0] for m in M]); t = M[0][tq]
            mrows.append(dict(k=k, mpi=MK[k], scen=S, est=q, n=len(M), truth=t, bias=v.mean()-t, bias_se=v.std(ddof=1)/np.sqrt(len(M)), sd=v.std(ddof=1)))
MD = pd.DataFrame(mrows)
# bias-corrected coverage: subtract the scenario-averaged correction (S2,S3) at that mass
def corr_at(k, est):
    sub = MD[(MD.k == k) & (MD.est == est) & MD.scen.isin(['S2', 'S3'])]
    if len(sub) < 2: return None
    b2, b3 = sub.bias.values; s2, s3 = sub.bias_se.values; c = -0.5*(b2+b3)
    return dict(c=c, sig=float(np.sqrt((abs(b2-b3)/2)**2+(c/2)**2+0.25*(s2**2+s3**2))), b2=b2, b3=b3)
cc = {est: {k: corr_at(k, est) for k in MK} for est in ('corrle4_D14_20', 'corrle4_D12_18')}
for i, r in MD.iterrows():
    if r.est in cc and cc[r.est][r.k] is not None:
        M = json.load(open(f'{P2ROOT}/mocks_v3_{r.k}_{r.scen}.json')); M = [m for m in M if 'error' not in m]
        v = np.array([m[r.est][0] for m in M])+cc[r.est][r.k]['c']; s = np.array([m[r.est][1] for m in M])
        MD.loc[i, 'bc_bias'] = v.mean()-r.truth; MD.loc[i, 'bc_cov68'] = (np.abs(v-r.truth) < s).mean(); MD.loc[i, 'bc_cov95'] = (np.abs(v-r.truth) < 1.96*s).mean()
MD.to_csv(P2ROOT+'/step5_v3_mocks.csv', index=False)

def interp(est, mpi):
    ks = [k for k in MK if cc[est][k] is not None]
    if not ks: return (0.0, 0.0)
    x = np.array([MK[k] for k in ks])
    o = np.argsort(x); x = x[o]; ks = [ks[i] for i in o]
    return (float(np.interp(mpi, x, [cc[est][k]['c'] for k in ks])), float(np.interp(mpi, x, [cc[est][k]['sig'] for k in ks])))

# ---------------- budget ----------------
def spin_radius(s, r, pk):
    p = s[pk][r]; g = abs(p[0]); mN, mD = float(s['mN'][r]), float(s['mD'][r]); eN = s['eN'][r]; eps = p[5:9]
    dN = np.array([[diag_from_lowest(mN+eN[si, i], mD+eps[i], g*ETA*F[i])-mN for i in range(4)] for si in range(2)])
    A = np.c_[F, F**2]; cN = np.array([np.linalg.lstsq(A, dN[si], rcond=None)[0] for si in range(2)])
    mu = 0.5*(cN[0, 0]-cN[1, 0]); cN[0, 0], cN[1, 0] = mu, -mu
    e2 = np.linalg.lstsq((F**2)[:, None], eps, rcond=None)[0][0]
    return radius(g, mD-mN, cN, e2)   # (pure, spin-split)
h = lambda D, t: (1-np.exp(-D))*np.exp(-D*t)/D
out = {}
for k in KAP:
    mpi = MPI[k]; s = ld('_D14_20', k); s12 = ld('', k); n = len(s['mN']); res = dict(mpi=mpi)
    raw, stat = cconst(s['binf_le4_12'][:, 14:21]); c, sc = interp('corrle4_D14_20', mpi)
    res.update(raw=raw, stat=stat, bias_corr=c, bias_corr_sig=sc, central=raw+c)
    res['all_field_raw'] = cconst(s['binf_12'][:, 14:21])[0]
    sysv = {}
    raw12 = cconst(s12['binf_le4_12'][:, 14:21])[0]; c12, _ = interp('corrle4_D12_18', mpi)
    sysv['Delta window 12:18'] = (raw12+c12)-(raw+c); res['raw_D12_18'] = raw12; res['bc_D12_18'] = raw12+c12
    rng = {f'{a}:{b}': cconst(s['binf_le4_12'][:, a:b+1])[0]-raw for a, b in ((16, 20), (14, 18), (14, 22), (16, 22))}
    res['ranges'] = rng; sysv['fit range'] = (max(0, *rng.values()), min(0, *rng.values()))
    tw = {f'{a}:{a+12}': cconst(s[f'binf_le4_{a}'][:, 14:21])[0]-raw for a in (8, 10)}
    res['trans_windows'] = tw; sysv['transition window'] = (max(0, *tw.values()), min(0, *tw.values()))
    sysv['coupling (all fields)'] = res['all_field_raw']-raw
    sysv['bias correction'] = sc
    # truncation bound with the le4 coupling: spin-split radius lowered by 2 sigma
    R = np.array([spin_radius(s, r, 'p_le4_12') for r in range(n)]); fpure, fspin = R[0]; fspin_se = se(R[1:, 1]); fpure_se = se(R[1:, 0])
    g = np.abs(s['p_le4_12'][:, 0]); gap = s['mD']-s['mN']; bpara = K*g**2/gap
    fc = fspin-2*fspin_se; u = (np.array([1, 2, 4])/fc)**2; tb = float(bpara[0]*np.prod(u/(1+u)))
    res.update(fc_pure=fpure, fc_pure_se=fpure_se, fc_spin=fspin, fc_spin_se=fspin_se, trunc_bound=tb,
               g=float(g[0]), g_se=se(g[1:]), g_all=float(abs(s['p_12'][0, 0])), g_all_se=se(np.abs(s['p_12'][1:, 0])),
               gap=float(gap[0]), gap_se=se(gap[1:]), gap_MeV=float(gap[0]*2116), bpara=float(bpara[0]), bpara_se=se(bpara[1:]),
               chi2_le4=float(s['chi2_le4_12'][0]), chi2_all=float(s['chi2_12'][0]), ndata=int(s['ndata']))
    sysv['truncation'] = (tb, 0.0)
    up = dn = 0.0
    for key, v in sysv.items():
        if isinstance(v, tuple): a, b = v
        elif key == 'bias correction': a, b = v, -v
        else: a, b = max(v, 0), min(v, 0)
        up += a**2; dn += b**2
    res['sys'] = {k_: (v if isinstance(v, tuple) else float(v)) for k_, v in sysv.items()}
    res['sys_up'], res['sys_dn'] = float(np.sqrt(up)), float(np.sqrt(dn))
    res['scale_rel'] = float(np.sqrt(0.06**2+0.15**2)); res['scale'] = res['central']*res['scale_rel']
    # positivity bracket at t=14, tau=6, with the le4 coupling
    be = s['beff']; T, W = 14, 6
    lo = be[:, T]+bpara*h(gap, T); hi = be[:, T]+(be[:, T+W]-be[:, T])/(1-np.exp(-gap*W))
    res.update(beff14=float(be[0, T]), beff14_se=se(be[1:, T]), lo=float(lo[0]), lo_se=se(lo[1:]), hi=float(hi[0]), hi_se=se(hi[1:]),
               production=cconst(be[:, 14:21]))
    out[k] = res
    print(f"{mpi:6.1f} raw {raw:.3f}({stat:.3f}) +corr {c:+.3f}({sc:.3f}) -> {raw+c:.2f}  +{res['sys_up']:.2f} -{res['sys_dn']:.2f}  scale {res['scale']:.2f} | "
          f"D12:18 {sysv['Delta window 12:18']:+.3f} rng {rng} tw {tw} coup {sysv['coupling (all fields)']:+.3f} trunc {tb:.4f} | g {g[0]:.3f}({se(g[1:]):.3f}) fc {fpure:.2f}/{fspin:.2f}({fspin_se:.2f}) | "
          f"bracket [{lo[0]:.2f}({se(lo[1:]):.2f}), {hi[0]:.2f}({se(hi[1:]):.2f})] beff14 {be[0,T]:.2f}")
json.dump(out, open(P2ROOT+'/step5_v3.json', 'w'), indent=1, default=float)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(MD.round(3).to_string(index=False))
