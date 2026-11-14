"""Full-pipeline bootstrap of the corrected estimator (referee point 8): resample the 108 bins of the 864 common
configurations with replacement, rerun the whole estimator chain (Delta mass fits, transition fit on f<=4, two-level
correction, constant fit, production O6), and compare the bootstrap spread with the jackknife errors.
Usage: python boot_corrected.py <k> <nboot>"""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, json, sys, os
sys.path.insert(0, P2ROOT); os.chdir(P2ROOT)
from step3 import load, BIN
from estimators import estimators
from multiprocessing import Pool

k, nb = sys.argv[1], int(sys.argv[2])
Na, Nb, D0, DXY = load(k); J = len(D0)//BIN
A = [x[:J*BIN].reshape(J, BIN, *x.shape[1:]) for x in (Na, Nb, D0, DXY)]
def one(b):
    rng = np.random.default_rng(777000+b); idx = rng.integers(0, J, J)
    arrs = [x[idx].reshape(J*BIN, *x.shape[2:]) for x in A]
    try: o = estimators(*arrs)
    except Exception as e: return dict(b=b, error=repr(e))
    return dict(b=b, **{a: list(v) for a, v in o.items()})
if __name__ == '__main__':
    full = {a: list(v) for a, v in estimators(Na[:J*BIN], Nb[:J*BIN], D0[:J*BIN], DXY[:J*BIN]).items()}
    with Pool(2) as p: res = p.map(one, range(nb), chunksize=2)
    json.dump(dict(full=full, boot=res), open(f'{P2ROOT}/paired/boot_corrected_{k}.json', 'w'))
    ok = [r for r in res if 'error' not in r]
    for key in ('corrle4_D14_20', 'corrle4_D12_18', 'production'):
        v = np.array([r[key][0] for r in ok]); s = np.array([r[key][1] for r in ok]); c = full[key][0]
        z = (v-c)/s
        print(k, key, f'full {c:.3f}({full[key][1]:.3f})  boot sd {v.std(ddof=1):.3f}  ratio {v.std(ddof=1)/full[key][1]:.2f}  '
              f'boot mean-full {v.mean()-c:+.3f}  stud cov68 {np.mean(np.abs(z)<1):.2f} cov95 {np.mean(np.abs(z)<1.96):.2f}  n={len(ok)}', flush=True)
