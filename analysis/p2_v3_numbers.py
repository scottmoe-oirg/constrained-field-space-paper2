import numpy as np, json
from step3 import KAP, MPI
J=108; K=0.013151; fac=0.29596
se=lambda v: float(np.sqrt((J-1)/J*np.sum((v-v.mean(0))**2,0)))
def cfit(Y):
    R=Y[1:]; d=R-R.mean(0); C=(J-1)/J*(d.T@d); Ci=np.linalg.inv(C); w=Ci.sum(1)/Ci.sum(); c=Y[0]@w
    r=Y[0]-c; return float(c), se(R@w), float(r@Ci@r)/(Y.shape[1]-1)
def slope(Y):
    t=np.arange(Y.shape[1]); A=np.c_[np.ones_like(t),t]
    R=Y[1:]; d=R-R.mean(0); Ci=np.linalg.inv((J-1)/J*(d.T@d)); M=np.linalg.solve(A.T@Ci@A, A.T@Ci)
    return float((M@Y[0])[1]), se((R@M.T)[:,1])
rows=[]
for k in KAP:
    s=np.load(f'step3_v3_D14_20_k{k}.npz'); g=np.abs(s['p_le4_12'][:,0]); ga=np.abs(s['p_12'][:,0]); gap=s['mD']-s['mN']; bp=K*g**2/gap
    b=s['binf_le4_12']; be=s['beff']
    r=dict(mpi=MPI[k], gap=gap[0]*2116, gap_se=se(gap[1:])*2116, g=g[0], g_se=se(g[1:]), mu=fac*g[0], mu_se=fac*se(g[1:]),
           bp=bp[0], bp_se=se(bp[1:]), dga=(ga-g)[0], dga_se=se((ga-g)[1:]), chi_le4=s['chi2_le4_12'][0]/71, chi_all=s['chi2_12'][0]/95,
           b10=(b[0,10],se(b[1:,10])), b14=(b[0,14],se(b[1:,14])), b20=(b[0,20],se(b[1:,20])), cfit=cfit(b[:,14:21]),
           slope_before=slope(be[:,14:21]), slope_after=slope(b[:,14:21]))
    rows.append(r); print({kk:(np.round(v,3) if not isinstance(v,tuple) else tuple(np.round(v,3))) for kk,v in r.items()})
json.dump(rows,open('p2_v3_numbers.json','w'),default=float,indent=1)
