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
import numpy as np, pandas as pd, sys; sys.path.insert(0, '.')
from style import *
d = pd.read_csv(P2ROOT+'/step2/step2_error_calibration.csv')
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
ax = axs[0]; x = np.arange(len(d)); w = 0.25
for j, (col, lab, c) in enumerate((('se_fixed', 'fixed covariance', GRAY), ('se_prod', 're-estimated (production)', BLUE), ('se_boot', 'full-pipeline bootstrap', INK))):
    ax.bar(x+(j-1)*w, d[col], w, color=c, label=lab)
ax.set_xticks(x); ax.set_xticklabels([f'{m:.0f} MeV' for m in d.mpi_MeV]); ax.set_ylabel(r'error on $\beta_{\rm O6}$'); clean(ax); ax.legend(frameon=False, fontsize=7)
ax = axs[1]
for j, (col, lab, c, pc) in enumerate((('sd_ub_over_se_fixed', 'fixed covariance', GRAY, 'p_fixed'), ('sd_ub_over_se_prod', 're-estimated (production)', BLUE, 'p_prod'))):
    b = ax.bar(x+(j-0.5)*0.35, d[col], 0.35, color=c, label=lab)
    for xi, v, p in zip(x, d[col], d[pc]): ax.text(xi+(j-0.5)*0.35, v+0.08, f'p={p:.3g}', ha='center', fontsize=7, color=INK)
ax.axhline(1, color=INK, lw=0.8, ls='--'); ax.text(-0.62, 1.07, 'ideal', fontsize=7, color=INK2, ha='left')
ax.set_xticks(x); ax.set_xticklabels([f'{m:.0f} MeV' for m in d.mpi_MeV]); ax.set_ylabel('null-contrast spread / quoted error'); clean(ax)
ax.set_ylim(0, 5.6); ax.legend(frameon=False, fontsize=7, loc='upper left')
fig.savefig('fig2_error_calibration.pdf'); fig.savefig('fig2_error_calibration.png', dpi=110)
