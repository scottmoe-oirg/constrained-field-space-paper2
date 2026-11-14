"""Budget v4 (draft05): step5_v3 plus the overlap-transfer systematic (paired/overlap_sys.json) and a two-sided truncation term."""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import json, numpy as np
S = json.load(open(P2ROOT+'/step5_v3.json')); O = json.load(open(P2ROOT+'/paired/overlap_sys.json'))['data']
BOOT = {337.7: 0.96, 693.0: 1.11}   # bootstrap sd / jackknife error of the corrected estimator (paired/log_boot.txt)
for k, r in S.items():
    fac = max(1.0, float(np.interp(r['mpi'], [337.7, 693.0], [0.96, 1.11]))); r['stat_jk'] = r['stat']; r['stat'] = r['stat']*fac; r['stat_factor'] = fac
    s = r['sys']; s['truncation'] = [r['trunc_bound'], -r['trunc_bound']]; s['overlap transfer'] = O[k]['overlap_sys']
    up = dn = 0.0
    for key, v in s.items():
        if isinstance(v, list): a, b = v
        elif key in ('bias correction', 'overlap transfer'): a, b = v, -v
        else: a, b = max(v, 0), min(v, 0)
        up += a**2; dn += b**2
    r['sys_up'], r['sys_dn'] = float(np.sqrt(up)), float(np.sqrt(dn))
    print(f"{r['mpi']:.0f} {r['central']:.2f}({r['stat']:.2f}) +{r['sys_up']:.2f} -{r['sys_dn']:.2f} ({r['scale']:.2f})  overlap {O[k]['overlap_sys']:.2f}")
json.dump(S, open(P2ROOT+'/step5_v4.json', 'w'), indent=1)
