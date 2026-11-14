"""Like-for-like comparison of field-space estimators with conventional choices (neutron, 992 configs).
Spin-averaged correlator = (a+b)/2 per config (= [C(+B,s1)+C(+B,s2)+C(-B,s1)+C(-B,s2)]/4, Andrei's C=(Re1+Re2)/2, field-even).
Andrei's recipe (reconstructed in stage2/stage3 docstrings from OCT_P.nb / OCT_N.nb): correlated simultaneous C0/CB fit, window 15:33,
jackknife bins of 10, single field 4B, factor 0.013047*z."""
import numpy as np, pandas as pd, sys
from scipy import stats
sys.path.insert(0,'.'); import beta_pipe as bp
KAP={'00':(0.1567,337.7),'01':(0.1566,361.5),'02':(0.1565,383.8),'03':(0.1564,404.9),'04':(0.1562,444.3),'05':(0.1546,693.0)}
K=bp.K; KA=0.013047; FAC={'stencil':K}
W={'O2 = 1B alone':np.array([1,0,0,0.]),'2B alone':np.array([0,1,0,0.]),'4B alone':np.array([0,0,1,0.]),'8B alone':np.array([0,0,0,1.]),
   'O4':bp.W4,'O6':bp.W6,'O8':np.linalg.solve(np.vander(np.array([1,4,16,64.]),4,increasing=True).T,np.array([1,0,0,0.]))}
def run(Sa,Sb,tmin,tmax,binsize):
    A=bp.SetData(Sa,tmin,tmax); B=bp.SetData(Sb,tmin,tmax); return bp.analysis(A,B,np.arange(len(Sa)),BIN=binsize)
rows=[]
for k,(kap,m) in KAP.items():
    Na=np.load(f'data/N_a_k{k}.npy'); Nb=np.load(f'data/N_b_k{k}.npy'); Nav=0.5*(Na+Nb)
    variants=[('spin-resolved',Na,Nb,14,20,8),('spin-resolved',Na,Nb,12,20,8),('spin-resolved',Na,Nb,15,33,10),
              ('spin-averaged',Nav,Nav,14,20,8),('spin-averaged',Nav,Nav,12,20,8),('spin-averaged',Nav,Nav,15,33,10)]
    for name,A_,B_,t0,t1,bs in variants:
        zf,zj=run(A_,B_,t0,t1,bs); J=len(zj); C=bp.jk_cov(zj)
        u=bp.N6@zf; T2=u**2/(bp.N6@C@bp.N6); p=1-stats.f.cdf(T2,1,J-1)
        for wn,w in W.items():
            rows.append(dict(mpi=m,corr=name,window=f'{t0}:{t1}',bins=bs,estimator=wn,beta=K*(w@zf),se=abs(K)*np.sqrt(w@C@w),p_null_O6=p))
        if (name,t0,t1)==('spin-averaged',15,33):
            rows.append(dict(mpi=m,corr=name,window='15:33',bins=10,estimator="Andrei recipe (4B, fac 0.013047)",beta=-KA*zf[2],se=KA*np.sqrt(C[2,2]),p_null_O6=p))
    print(k,'done',flush=True)
d=pd.DataFrame(rows); d.to_csv('conventional_comparison.csv',index=False)
