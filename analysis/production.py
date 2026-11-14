"""Production field-even analysis (window 14:20, bins of 8, temporal covariance re-estimated per replica) at all six masses,
on the 992 neutron configurations: single fields, O2-O8, jackknife errors and the O4/O6 null tests (Hotelling/F reference).
Writes production.csv (Tables VI and XIII 'production' entries) and production_zjk_k??.npy (z_f full sample + 124 replicas),
which the injection test reads. Mirrors the legacy Stage 3-5 production chain (beta_production.csv) to ~1e-6 in beta."""
import numpy as np, pandas as pd, sys, os
from scipy.stats import f as Fd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beta_pipe as bp
from step3 import KAP, MPI
W = {'f1': np.eye(4)[0], 'f2': np.eye(4)[1], 'f4': np.eye(4)[2], 'f8': np.eye(4)[3], 'O2': np.eye(4)[0],
     'O4': np.array([4/3, -1/3, 0, 0]), 'O6': np.array([64/45, -4/9, 1/45, 0]), 'O8': np.array([4096/2835, -64/135, 4/135, -1/2835])}
N6 = np.array([-64., 84, -21, 1]); N4 = np.array([[4., -5, 1, 0], [20, -21, 0, 1]])
rows = []
for k in (sys.argv[1:] or KAP):
    Sa = bp.SetData(np.load(f'data/N_a_k{k}.npy'), 14, 20); Sb = bp.SetData(np.load(f'data/N_b_k{k}.npy'), 14, 20)
    zf, zj = bp.analysis(Sa, Sb, np.arange(992)); J = len(zj); C = bp.jk_cov(zj)
    np.save(f'production_zjk_k{k}.npy', np.vstack([zf, zj]))
    r = dict(kappa_index=k, mpi=MPI[k], J=J)
    for n, w in W.items(): r[n] = bp.K*(w@zf); r[n+'_se'] = abs(bp.K)*np.sqrt(w@C@w)
    u6 = N6@zf; T6 = u6**2/(N6@C@N6); r['T2_O6'] = T6; r['p_O6'] = Fd.sf(T6, 1, J-1)
    u4 = N4@zf; T4 = float(u4@np.linalg.solve(N4@C@N4.T, u4)); r['T2_O4'] = T4; r['p_O4'] = Fd.sf(T4*(J-2)/(2*(J-1)), 2, J-2)
    rows.append(r); print({a: (round(b, 5) if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
pd.DataFrame(rows).to_csv('production.csv', index=False)
