"""Fig. 4: the spin-averaging artefact. beta from the symmetric-window recipe (window t0:48-t0) vs window start, spin-averaged vs
spin-resolved, single 8B field (conventional normalisation) and O6, at 338 and 693 MeV."""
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
a = pd.read_csv(P2ROOT+'/andrei_faithful.csv'); a['t0'] = a.window.str.split(':').str[0].astype(int)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, constrained_layout=True)
for ax, mpi in zip(axs, (337.7, 693.0)):
    for corr, c, nm in (('spin-averaged', ORANGE, 'arithmetic spin average'), ('spin-resolved', BLUE, 'spin-resolved')):
        s = a[(a.mpi == mpi) & (a['corr'] == corr)].sort_values('t0')
        ax.errorbar(s.t0-0.12, s.beta_8B_fac, yerr=s.se_8B, fmt='s', ms=3.6, color=c, mfc=SURF, elinewidth=1, capsize=0, label=f'{nm}, $f$ = 8 alone')
        ax.errorbar(s.t0+0.12, s.beta_O6, yerr=s.se_O6, fmt='o', ms=3.8, color=c, elinewidth=1, capsize=0, label=f'{nm}, O6')
    ax.axvline(15, color=INK2, lw=0.7, ls=':'); ax.text(15.2, 0.3, 'archival\nwindow 15:33', fontsize=7, color=INK2)
    ax.set_xlabel('window start $t_0$ (window $t_0$:48$-t_0$)'); ax.set_title(f'$m_\\pi$ = {mpi:.0f} MeV', loc='left', fontsize=9.5, color=INK); clean(ax)
axs[0].set_ylabel(r'$\beta_M^{\,n}$ ($10^{-4}$ fm$^3$)'); axs[0].set_ylim(0, 9.6)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=7.3, loc='outside lower center', ncol=4)
fig.savefig('fig4_spin_artefact.pdf', metadata={'CreationDate': None}); fig.savefig('fig4_spin_artefact.png', dpi=110)
