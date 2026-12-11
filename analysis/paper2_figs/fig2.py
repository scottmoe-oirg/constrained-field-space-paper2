"""Fig. 2: error calibration. Left: error on beta_O6 from fixed covariance, re-estimated covariance (production), and full-pipeline
bootstrap. Right: true spread of the O6 null contrast (bootstrap) divided by its quoted error, fixed vs re-estimated (ideal 1),
with the null-test p-values."""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, pandas as pd, json, sys; sys.path.insert(0, '.')
from style import *
d = pd.read_csv(P2ROOT+'/step2/step2_error_calibration.csv')
# null-test p-values from the fits converged to the exact chi^2 minimum (t2fix/indep_beta.py), as in Table III
T = json.load(open(P2ROOT+'/t2fix/indep_beta_k00_k05.json'))
kk = {337.7: 'k00', 693.0: 'k05'}
d['p_fixed_exact'] = [T[kk[m]+'_fixed']['p_O6'] for m in d.mpi_MeV]
d['p_prod_exact'] = [T[kk[m]+'_reest']['p_O6'] for m in d.mpi_MeV]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
ax = axs[0]; x = np.arange(len(d)); w = 0.25
for j, (col, lab, c) in enumerate((('se_fixed', 'fixed covariance', GRAY), ('se_prod', 're-estimated (production)', BLUE), ('se_boot', 'full-pipeline bootstrap', INK))):
    ax.bar(x+(j-1)*w, d[col], w, color=c, label=lab)
ax.set_xticks(x); ax.set_xticklabels([f'{m:.0f} MeV' for m in d.mpi_MeV]); ax.set_ylabel(r'error on $\beta_{\rm O6}$ ($10^{-4}$ fm$^3$)'); clean(ax); ax.legend(frameon=False, fontsize=7)
ax = axs[1]
for j, (col, rcol, lab, c, pc) in enumerate((('sd_ub_over_se_fixed', 'mad_ub_over_se_fixed', 'fixed covariance', GRAY, 'p_fixed_exact'),
                                            ('sd_ub_over_se_prod', 'mad_ub_over_se_prod', 're-estimated (production)', BLUE, 'p_prod_exact'))):
    xx = x+(j-0.5)*0.35
    ax.bar(xx, d[col], 0.35, color=c, label=lab)
    ax.plot(xx, d[rcol], 'D', ms=4.5, mfc=SURF, mec=INK, mew=0.9, ls='none', label='robust spread (MAD)' if j == 1 else None)
    for xi, v, p in zip(xx, d[col], d[pc]):
        ptxt = f'p={p:.2g}' if p >= 1e-3 else f'p={p:.1e}'.replace('e-0', r'$\times10^{-').replace('e-', r'$\times10^{-') + ('}$' if p < 1e-3 else '')
        ax.text(xi, max(v, 1.0)+0.12, ptxt, ha='center', fontsize=7, color=INK)
ax.axhline(1, color=INK, lw=0.8, ls='--'); ax.text(0.5, 1.07, 'calibrated', fontsize=7, color=INK2, ha='center')
ax.set_xticks(x); ax.set_xticklabels([f'{m:.0f} MeV' for m in d.mpi_MeV])
ax.set_ylabel('bootstrap s.d. of null contrast\n/ quoted jackknife error', fontsize=8); clean(ax)
ax.set_ylim(0, 5.8); ax.legend(frameon=False, fontsize=7, loc='upper left')
fig.savefig('fig2_error_calibration.pdf', metadata={'CreationDate': None}); fig.savefig('fig2_error_calibration.png', dpi=110)
