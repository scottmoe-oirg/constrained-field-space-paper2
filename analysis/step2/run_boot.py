"""Full-pipeline block bootstrap: each replicate resamples the 124 bins of 8 configs with replacement and reruns the
unchanged production analysis (central fits + delete-one-bin jackknife, covariance re-estimated per replica)."""
import numpy as np, sys, json, time
from multiprocessing import Pool
import beta_pipe as bp
k=sys.argv[1]; nb=int(sys.argv[2]); tmin,tmax=14,20
def init():
    global Sa,Sb; Sa=bp.SetData(np.load(f'data/N_a_k{k}.npy'),tmin,tmax); Sb=bp.SetData(np.load(f'data/N_b_k{k}.npy'),tmin,tmax)
def one(b):
    rng=np.random.default_rng(20261021000+100*int(k)+b); bins=rng.integers(0,124,124)
    rows=(bins[:,None]*8+np.arange(8)).ravel()
    zf,zj=bp.analysis(Sa,Sb,rows); return zf,zj
if __name__=='__main__':
    t0=time.time()
    with Pool(2,initializer=init) as p: res=p.map(one,range(nb),chunksize=5)
    np.savez(f'boot_k{k}.npz',zf=np.array([r[0] for r in res]),zj=np.array([r[1] for r in res]))
    print(k,'done',time.time()-t0)
