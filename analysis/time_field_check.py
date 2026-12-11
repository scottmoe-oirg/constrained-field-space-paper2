"""Paired cross-field check of the Euclidean-time rise (Sec. IV C, item 1).

For each field f, the change of the reduced effective shift z_f(t) = dm_eff(t)/(eta f)^2 (spin sets averaged) between t1 and t2
is compared with its change at f = 1, replica by replica on the 864 common configurations (108 jackknife bins).
A rise carried by the B^2 coefficient gives ratios near 1 at every field; a rise from a B^4 (B^6) term gives f^2 (f^4).
Input: step3_v3_D14_20_k??.npz (array dm[replica, set, field, t]). Output: time_field_check.json.
"""
import os as _os, json
import numpy as np


def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d


P2ROOT = _p2root()
ETA = 0.001364; F = np.array([1., 2., 4., 8.]); K = -0.013151; J = 108
MPI = {'00': 337.7, '01': 361.5, '02': 383.8, '03': 404.9, '04': 444.3, '05': 693.0}


def jk_se(v):
    return np.sqrt((J-1)/J*np.sum((v-v.mean(0))**2, 0))


out = {}
for k in MPI:
    dm = np.load(f'{P2ROOT}/step3_v3_D14_20_k{k}.npz')['dm'].mean(1)       # replica, field, t
    z = dm/(ETA*F)[None, :, None]**2
    res = {}
    for t1, t2 in ((10, 20), (12, 20), (10, 16)):
        d = K*(z[:, :, t2]-z[:, :, t1])                                     # change of the single-field beta
        r = d/d[:, [0]]
        res[f'{t1}:{t2}'] = dict(dbeta=d[0].tolist(), dbeta_se=jk_se(d[1:]).tolist(),
                                 ratio=r[0].tolist(), ratio_se=jk_se(r[1:]).tolist())
    out[k] = dict(mpi=MPI[k], windows=res)
json.dump(out, open(f'{P2ROOT}/time_field_check.json', 'w'), indent=1)
for k in ('00', '05'):
    w = out[k]['windows']['10:20']
    print(MPI[k], 'ratio f=2,4,8:', np.round(w['ratio'][1:], 3), '+-', np.round(w['ratio_se'][1:], 3))
