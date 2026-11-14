"""Referee round 4, point 2: predictive calibration of the joint window test.
(a) leave-one-out: each mock's distance uses the mean/covariance of the other 99; the data's distance uses all 100.
(b) independent: mean/covariance from the M2 (v3) set, reference distances from the fresh M2 set (v4fresh, seed 50000)."""
import json, os, numpy as np
B=os.path.dirname(os.path.abspath(__file__))+'/..'
W=['GDg 6:20','GD 8:20','GD 10:20','GD 12:20']; out={}
def dist(x, mu, C): return float((x-mu)@np.linalg.solve(C, x-mu))
def mat(fn): Q=json.load(open(fn)); return np.array([[q[w][0]-q['two_level'] for w in W] for q in Q])
for k in ('00','05'):
    P=json.load(open(f'{B}/paired/paired_{k}_geo.json')); tl=np.array(P['two_level'])
    dd=np.array([np.array(P[w]['beta'])[0]-tl[0] for w in W]); out[k]={}
    for sc in ('S1','S2','S3'):
        M=mat(f'{B}/nonly_v3_{k}_{sc}.json'); n=len(M)
        mu=M.mean(0); C=np.cov(M.T); q_data=dist(dd,mu,C)
        q_in=np.array([dist(m,mu,C) for m in M])
        q_loo=np.array([dist(M[i], np.delete(M,i,0).mean(0), np.cov(np.delete(M,i,0).T)) for i in range(n)])
        # data distance with each 99-subset, averaged, for exact exchangeability
        q_data99=np.array([dist(dd, np.delete(M,i,0).mean(0), np.cov(np.delete(M,i,0).T)) for i in range(n)])
        r=dict(Q=q_data, p_insample=float(np.mean(q_in>=q_data)), p_loo=float(np.mean(q_loo>=q_data)),
               p_loo_pairwise=float(np.mean(q_loo>=q_data99)), n_ge_loo=int(np.sum(q_loo>=q_data)),
               q_loo_median=float(np.median(q_loo)), q_in_median=float(np.median(q_in)))
        if sc=='S2':
            F=mat(f'{B}/nonly_v4fresh_{k}_S2_50000.json'); q_f=np.array([dist(m,mu,C) for m in F])
            r.update(p_indep=float(np.mean(q_f>=q_data)), n_ge_indep=int(np.sum(q_f>=q_data)), n_indep=len(F), q_indep_median=float(np.median(q_f)))
        out[k][sc]=r; print(k, sc, {a:(round(b,3) if isinstance(b,float) else b) for a,b in r.items()})
json.dump(out, open(f'{B}/paired/window_joint_loo.json','w'), indent=1)
