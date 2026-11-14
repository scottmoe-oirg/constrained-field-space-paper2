"""Delta-partner control, field-even form (2026-11-07, referee M3): the geometric mean of the two spin-aligned ratios,
P_f(t) = sqrt(R_X R_Y), R_X = C_X(f,t)/C_D(0,t), removes the linear Zeeman energy of each Delta state exactly
(the arithmetic mean used before carries the cosh(mu B t) artefact). Also reports the arithmetic mean for comparison."""
import numpy as np, csv
from transition_check import load
ST = [('n-D0', 'Delta0', 'n'), ('p-D+', 'Delta+', 'p'), ('p-D++', 'Delta++', 'none'), ('n-D-', 'Delta-', 'none')]
rows = []
for k, mpi in (('00', 337.7), ('05', 693.0)):
    for pair, lab, partner in ST:
        Na, Nb, D0, DXY = load(pair, k); n = len(D0); J = n//8
        Dn = DXY[:J*8].reshape(J, 8, *DXY.shape[1:]).sum(1); D0n = D0[:J*8].reshape(J, 8, -1).sum(1); tD, t0 = Dn.sum(0), D0n.sum(0)
        def q(drop):
            R = (tD-Dn[drop].sum(0))/(t0-D0n[drop].sum(0))           # (2 sets, 4 fields, t)
            G = np.sqrt(R[0]*R[1]); A = 0.5*(R[0]+R[1])
            return np.array([G[2, 20], G[3, 20], G[3, 20]/G[3, 12], A[3, 20], A[3, 20]/A[3, 12],
                             np.log(G[3, 12]/G[3, 13])-np.log(G[3, 19]/G[3, 20])])   # last: change of eff. shift 12->20 (f=8)
        f = q([]); rp = np.array([q([j]) for j in range(J)]); se = np.sqrt((J-1)/J*((rp-rp.mean(0))**2).sum(0))
        fm = lambda i, d=3: f'{f[i]:.{d}f}({round(se[i]*10**d):d})'
        rows.append(dict(mpi=mpi, state=lab, partner=partner, n_cfg=n, G4_t20=fm(0), G8_t20=fm(1), Ggrowth8=fm(2),
                         A8_t20=fm(3), Agrowth8=fm(4), dEeff8_12to20=fm(5, 4)))
        print(rows[-1], flush=True)
with open('delta_partner_control_v3.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
