"""Mock coverage runs: python run_step4.py <k> <scenario> <nmock> [offset]. Saves mocks_<k>_<scen>.json (one dict per mock)."""
import numpy as np, sys, json, time
from multiprocessing import Pool
from step4 import Noise, scenario
from estimators import estimators
k, scen, nm = sys.argv[1], sys.argv[2], int(sys.argv[3]); off = int(sys.argv[4]) if len(sys.argv) > 4 else 0
BT = {'00': 3.0, '05': 3.3, '04': 3.2}
_nz = None
def init():
    global _nz; _nz = Noise(k)
def one(i):
    seed = 20261022 + 100000*int(k) + 1000*int(scen[1:]) + off + i
    sc = scenario(k, scen, BT[k]); m = _nz.mock(sc, np.random.default_rng(seed))
    try: o = estimators(*m)
    except Exception as e: return dict(seed=seed, error=repr(e))
    return dict(seed=seed, truth=sc['beta_true'], beta_para_true=sc['beta_para'], g_true=sc['g'], gap_true=sc['gap'],
                **{a: list(b) for a, b in o.items()})
if __name__ == '__main__':
    t0 = time.time()
    with Pool(2, initializer=init) as p: res = p.map(one, range(nm), chunksize=2)
    json.dump(res, open(f'mocks{__import__("os").environ.get("MTAG","")}_{k}_{scen}{"_"+str(off) if off else ""}.json', 'w'))
    print(k, scen, nm, 'done', round(time.time()-t0), 's', sum('error' in r for r in res), 'errors', flush=True)
