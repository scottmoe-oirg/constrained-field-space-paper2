"""Andrei's OCT_N.nb recipe as written in the notebook (read 2026-10-21 from master-files/OCT_N.nb):
spin-averaged field-even correlator getprop2 = mean over +-B of (Re1+Re2)/2; single field f=4 -> fld[[4]] = 8 eta (8B);
correlated C0/CB fit, symmetric windows {10+ff, 38-ff}, ff=0..12; beta = -fac*dm with fac = 1e4*2*(1/137)*0.093^3/(9*fld^2).
Errors here: jackknife with bins of 10 (the notebook propagates the sample covariance through the Hessian, i.e. no binning).
Also: the same fit on the spin-resolved correlators, 8B alone and O6, for contrast."""
import numpy as np, pandas as pd, sys
from multiprocessing import Pool
sys.path.insert(0,'.'); import beta_pipe as bp
KAP={'00':337.7,'01':361.5,'02':383.8,'03':404.9,'04':444.3,'05':693.0}
FAC=1e4*2*(1/137)*0.093**3/9      # times 1/(eta f)^2 -> fac*dm = FAC*z
WIN=[(10+f,38-f) for f in range(13)]
def job(arg):
    k,(t0,t1)=arg; Na=np.load(f'data/N_a_k{k}.npy'); Nb=np.load(f'data/N_b_k{k}.npy'); Nav=0.5*(Na+Nb); out=[]
    for name,A,B in (('spin-averaged',Nav,Nav),('spin-resolved',Na,Nb)):
        zf,zj=bp.analysis(bp.SetData(A,t0,t1),bp.SetData(B,t0,t1),np.arange(len(A)),BIN=10); C=bp.jk_cov(zj)
        out.append(dict(mpi=KAP[k],corr=name,window=f'{t0}:{t1}',beta_8B_fac=-FAC*zf[3],se_8B=FAC*np.sqrt(C[3,3]),
                        beta_O6=bp.K*(bp.W6@zf),se_O6=abs(bp.K)*np.sqrt(bp.W6@C@bp.W6)))
    return out
if __name__=='__main__':
    with Pool(2) as p: res=p.map(job,[(k,w) for k in KAP for w in WIN],chunksize=3)
    pd.DataFrame([r for x in res for r in x]).to_csv('andrei_faithful.csv',index=False); print('done')
