import numpy as np, pandas as pd, time, sys
from scipy import stats
import beta_pipe as bp
ref=pd.read_csv('data/beta_O6_N_rebuilt.csv'); ref=ref[ref.window=='14:20']
for k,kap in (('00',0.1567),('05',0.1546)):
    Sa=bp.SetData(np.load(f'data/N_a_k{k}.npy'),14,20); Sb=bp.SetData(np.load(f'data/N_b_k{k}.npy'),14,20)
    t0=time.time(); zf,zj=bp.analysis(Sa,Sb,np.arange(992)); s=bp.summarize(zf,zj)
    r=ref[ref.kappa==kap].iloc[0]
    print(k, f"{time.time()-t0:.1f}s", f"beta {s['beta_O6']:.6f} vs {r.beta_O6:.6f}", f"se {s['se_O6']:.6f} vs {r.beta_se:.6f}", f"p {1-stats.f.cdf(s['T2'],1,123):.4f} vs {r.p_null_O6:.4f}",flush=True)
