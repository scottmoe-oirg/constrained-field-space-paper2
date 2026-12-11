#!/usr/bin/env python3
"""Summary of h_check.py: values with jackknife errors, and paired-jackknife shifts relative to V0 (paper 2's model).
Usage: python3 h_check_summary.py [out_dir, default .]"""
import os, sys, numpy as np
sys.path.insert(0, os.environ.get('PAPER2_ROOT') or os.path.dirname(os.path.abspath(__file__))); import step3 as s3
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
for k, mpi in (('00', 338), ('05', 693)):
    z = np.load(os.path.join(OUT, f'h_check_k{k}.npz')); se = lambda v: s3.jk_se(v[1:])
    print(f'\n{mpi} MeV (J = {len(z["g_V0"])-1}):  V0 = paper 2 model; V1 + h; V2 + h + Delta0 Zeeman; V3 + h + Zeeman + g3')
    for v in ('V0', 'V1', 'V2', 'V3'):
        g, b = z[f'g_{v}'], z[f'binf_{v}']; line = f'  {v}: g = {g[0]:.3f}({se(g):.3f})  beta_inf(14..20) = {b[0]:.3f}({se(b):.3f})  chi2 = {z[f"chi2_{v}"][0]:.1f}'
        if v != 'V0':
            dg, db = g-z['g_V0'], b-z['binf_V0']
            line += f'  h = {z[f"h_{v}"][0]:.2f}({se(z[f"h_{v}"]):.2f})  | shift vs V0: dg = {dg[0]:+.3f}({se(dg):.3f})  dbeta = {db[0]:+.3f}({se(db):.3f})'
        print(line)
    print(f'  paper 2 correction() reproduced: max |diff| over replicas = {np.max(np.abs(z["binf_V0"]-z["binf_V0_paper2fn"])):.1e}')
