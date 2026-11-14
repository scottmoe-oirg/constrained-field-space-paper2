"""Two-level parameters per mass from the step-3 v2 full-sample fit (transition 12:24, Delta 12:18), reconstructed diagonals."""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, sys
sys.path.insert(0, P2ROOT)
from step3 import diag_from_lowest, ETA, F, K, KAP, MPI
def params(k, tag=''):
    s = np.load(f'{P2ROOT}/step3{tag}_k{k}.npz'); p = s['p_12'][0]; g = abs(p[0]); mN, mD = float(s['mN'][0]), float(s['mD'][0])
    eN = s['eN'][0]; eps = p[5:9]
    # diagonal neutron energies per spin set and field (eigenvalue -> diagonal, exact 2x2)
    dN = np.array([[diag_from_lowest(mN+eN[si, i], mD+eps[i], g*ETA*F[i]) - mN for i in range(4)] for si in range(2)])
    # fit diag shifts: neutron set s: mu_s f + q f^2 ; Delta: e2 f^2
    A = np.c_[F, F**2]
    cN = np.array([np.linalg.lstsq(A, dN[si], rcond=None)[0] for si in range(2)])     # (2,2): [mu_s, q_s]
    mu = 0.5*(cN[0, 0]-cN[1, 0]); cN[0, 0], cN[1, 0] = mu, -mu   # field-even pairing: spin slopes are equal and opposite
    e2 = np.linalg.lstsq((F**2)[:, None], eps, rcond=None)[0][0]
    return dict(k=k, mpi=MPI[k], g=g, mN=mN, mD=mD, gap=mD-mN, cN=cN, e2=e2, eN=eN, eps=eps, dN=dN)
