"""Transition-fit check for any nucleon/Delta pair (step-3 v2 numerics, transition window 12:24, Delta mass 12:18).
pairs: n-D0 (reference), p-D+ (isospin partner: g_p should equal g_n), p-D++ and n-D- (no nucleon partner: g ~ 0).
Joint jackknife on the configurations common to the pair, bins of 8; block-diagonal weight re-estimated per replica."""
import numpy as np, sys, json
from step3 import bp, mass_fit, fit_delta, delta_model, ETA, F, K
from run_step3 import chol_weight
from scipy.optimize import least_squares
BIN=8; T1,T2=12,24
def deltas(D):
    D0=-0.5*(D[:,0,:,0]+D[:,0,:,1])
    X=np.stack([-0.5*(D[:,1+2*i,:,0]+D[:,2+2*i,:,1]) for i in range(4)],1); Y=np.stack([-0.5*(D[:,1+2*i,:,1]+D[:,2+2*i,:,0]) for i in range(4)],1)
    return D0,np.stack([X,Y],1)
def load(pair,k):
    nuc,dl=pair.split('-',1); st={'D0':'D0','D+':'DP','D++':'DPP','D-':'DM'}[dl]
    if st=='D0':
        c=np.load('data/common_cfg.npz'); iN=c['iN']; D=np.load(f'data/D0_k{k}.npy')
    else:
        c=np.load(f'data_dec/common_{st}.npz'); iN=c['iP']; D=np.load(f'data_dec/{st}_k{k}.npy')
    src='data' if nuc=='n' else 'data_dec'; pre='N' if nuc=='n' else 'P'
    Na=np.load(f'{src}/{pre}_a_k{k}.npy')[iN]; Nb=np.load(f'{src}/{pre}_b_k{k}.npy')[iN]
    D0,DXY=deltas(D); return Na,Nb,D0,DXY
def run(pair,k):
    Na,Nb,D0,DXY=load(pair,k); n=len(D0); J=n//BIN; rows=np.arange(J*BIN)
    Dn=DXY[:J*BIN].reshape(J,BIN,*DXY.shape[1:]).sum(1); D0n=D0[:J*BIN].reshape(J,BIN,-1).sum(1); totD,tot0=Dn.sum(0),D0n.sum(0)
    t=np.arange(T1,T2+1); tf=t.astype(float); out=dict(g=[],chi2=[],gap=[],g4=[],g8=[])
    for r in range(J+1):
        drop=[] if r==0 else [r-1]; rr=rows if r==0 else np.r_[rows[:(r-1)*BIN],rows[r*BIN:]]
        mN=mass_fit(Na[:,0],rr,14,20); mD=mass_fit(D0,rr,12,18); eN=np.zeros((2,4))
        for s,S in enumerate((Na,Nb)):
            SD=bp.SetData(S,14,20)
            for f in range(4):
                mu,cov=SD.stats(f,rr); sig,W=bp.whiten(cov); eN[s,f]=bp.fit(mu,sig,W,SD.t)[2]
        R=((totD-Dn[drop].sum(0))/(tot0-D0n[drop].sum(0)))[:,:,t]
        sub=np.array([((totD-Dn[drop+[q]].sum(0))/(tot0-D0n[drop+[q]].sum(0)))[:,:,t].ravel() for q in range(J) if q not in drop]); Wm=chol_weight(sub)
        if r==0:
            best=None
            for g0 in (0.05,1.,3.,5.,8.):
                p,c=fit_delta(R,Wm,tf,mN,mD,eN,np.r_[g0,np.ones(4),np.zeros(4)])
                if best is None or c<best[1]: best=(p,c)
            p,c=best; p0=p; ps,cs=fit_delta(R,Wm,tf,mN,mD,eN[::-1],p)
            # zero-coupling fit: same model with g fixed at 0 (pure per-field amplitude + shift)
            f0=lambda q: (Wm@(delta_model(np.r_[0.,q],tf,mN,mD,eN)-R).ravel())
            s0=least_squares(f0,p[1:],method='lm',xtol=1e-12,ftol=1e-12); c_g0=float(s0.fun@s0.fun)
            info=dict(chi2=c,chi2_swapped=cs,chi2_g0=c_g0,ndata=R.size,dof=R.size-9)
        else:
            p,c=fit_delta(R,Wm,tf,mN,mD,eN,p0)
        out['g'].append(abs(p[0])); out['chi2'].append(c); out['gap'].append(mD-mN)
        for fi,key in ((2,'g4'),(3,'g8')):
            blk=[fi,4+fi]; nt=len(t); idx=np.concatenate([np.arange(b*nt,(b+1)*nt) for b in blk]); Wf=Wm[np.ix_(idx,idx)]; Rf=R[:,fi]
            def res(q,fi=fi):
                pp=p.copy(); pp[0]=q[0]; pp[1+fi]=q[1]; pp[5+fi]=q[2]
                return Wf@delta_model(pp,tf,mN,mD,eN)[:,fi].ravel()-Wf@Rf.ravel()
            out[key].append(abs(least_squares(res,[p[0],p[1+fi],p[5+fi]],method='lm',xtol=1e-12,ftol=1e-12).x[0]))
    o={k_:np.array(v) for k_,v in out.items()}; np.savez(f'trans_{pair}_k{k}.npz',**o)
    se=lambda v: float(np.sqrt((J-1)/J*np.sum((v[1:]-v[1:].mean())**2)))
    res=dict(pair=pair,k=k,n_cfg=n,J=J,g=float(o['g'][0]),g_se=se(o['g']),g4=float(o['g4'][0]),g4_se=se(o['g4']),g8=float(o['g8'][0]),g8_se=se(o['g8']),
             gap_MeV=float(o['gap'][0]*2116),gap_se_MeV=se(o['gap'])*2116,mu_tr=0.88658*float(o['g'][0])/3,**info)
    print(json.dumps(res),flush=True); return res
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])
