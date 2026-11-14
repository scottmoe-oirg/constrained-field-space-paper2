"""Referee round 2, point 3: joint window dependence of the paired differences (neutron-only minus two-level),
data vs mocks that carry all four windows on the same configurations."""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import json, numpy as np
J=108; se=lambda v: float(np.sqrt((J-1)/J*np.sum((v[1:]-v[1:].mean())**2)))
W=['GDg 6:20','GD 8:20','GD 10:20','GD 12:20']; out={}
for k in ('00','05'):
    P=json.load(open(f'{P2ROOT}/paired/paired_{k}_geo.json')); tl=np.array(P['two_level'])
    D=np.array([np.array(P[w]['beta'])-tl for w in W]); dd=D[:,0]; prog=D[3]-D[1]
    out[k]=dict(data=dd.tolist(), rise=float(prog[0]), rise_se=se(prog))
    print(k,'data diffs',dd.round(3),' rise 8->12 =',round(prog[0],3),'+-',round(se(prog),3))
    for sc in ('S1','S2','S3'):
        Q=json.load(open(f'{P2ROOT}/nonly_v3_{k}_{sc}.json'))
        M=np.array([[q[w][0]-q['two_level'] for w in W] for q in Q]); p=M[:,3]-M[:,1]
        mu=M.mean(0); C=np.cov(M.T); x=dd-mu; m2=float(x@np.linalg.solve(C,x))
        mm=np.array([(m-mu)@np.linalg.solve(C,m-mu) for m in M])
        r=dict(rise_mean=float(p.mean()), rise_sd=float(p.std(ddof=1)), z=float((prog[0]-p.mean())/p.std(ddof=1)), frac_ge=float(np.mean(p>=prog[0])), joint_chi2=m2, joint_p=float(np.mean(mm>=m2)))
        out[k][sc]=r; print('  ',sc,{a:round(b,3) for a,b in r.items()})
json.dump(out,open(P2ROOT+'/paired/window_joint.json','w'),indent=1)
