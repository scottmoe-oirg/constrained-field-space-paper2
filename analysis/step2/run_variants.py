"""Central analysis at kappa k: production (reest, bin 8), fixed covariance (bin 8), production with bin 16 and bin 4."""
import numpy as np, sys
import beta_pipe as bp
k=sys.argv[1]
Sa=bp.SetData(np.load(f'data/N_a_k{k}.npy'),14,20); Sb=bp.SetData(np.load(f'data/N_b_k{k}.npy'),14,20)
out={}
for name,kw in (('reest_b8',{}),('fixed_b8',{'cov_mode':'fixed'}),('reest_b16',{'BIN':16}),('reest_b4',{'BIN':4})):
    zf,zj=bp.analysis(Sa,Sb,np.arange(992),**kw); out[name+'_zf']=zf; out[name+'_zj']=zj; print(k,name,bp.summarize(zf,zj),flush=True)
np.savez(f'variants_k{k}.npz',**out)
