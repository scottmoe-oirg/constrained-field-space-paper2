"""Fig. 6 (v3): beta_eff(t) and the two-level corrected beta_inf(t) at 338 and 693 MeV; transition fit on f<=4, Delta window 14:20
central, 12:18 and 10:16 as band; production window shaded; bias-corrected value as a band; positivity bracket at t=14 (tau=6)."""
import os as _os, sys as _sys
def _p2root():
    r = _os.environ.get('PAPER2_ROOT')
    if r: return r
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'beta_pipe.py')): d = _os.path.dirname(d)
    return d
P2ROOT = _p2root()
import numpy as np, json, sys; sys.path.insert(0, '.')
from style import *
J = 108; se = lambda v: np.sqrt((J-1)/J*np.sum((v-v.mean(0))**2, 0))
S5 = json.load(open(P2ROOT+'/step5_v4.json'))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, constrained_layout=True)
for ax, (mpi, k) in zip(axs, ((337.7, '00'), (693.0, '05'))):
    D = {lab: np.load(f'{P2ROOT}/step3_v3{tag}_k{k}.npz') for lab, tag in (('14:20', '_D14_20'), ('12:18', ''), ('10:16', '_D10_16'))}
    t = np.arange(6, 23); bi = {lab: d['binf_le4_12'][0, t] for lab, d in D.items()}
    c = D['14:20']; be = c['beff']
    ax.axvspan(14, 20, color=GRID, alpha=0.6, lw=0)
    ax.fill_between(t, np.min(list(bi.values()), 0), np.max(list(bi.values()), 0), color=BLUE, alpha=0.15, lw=0, label=r'range over $\Delta$ windows 10:16–14:20')
    ax.errorbar(t, be[0, t], yerr=se(be[1:, t]), fmt='o', ms=4, mfc=SURF, mec=INK2, color=INK2, elinewidth=1, capsize=0, label=r'$\beta_{\rm eff}(t)$ (uncorrected)')
    ax.errorbar(t+0.15, bi['14:20'], yerr=se(c['binf_le4_12'][1:, t]), fmt='o', ms=4, color=BLUE, elinewidth=1, capsize=0, label=r'two-level corrected ($\Delta$ 14:20)')
    r = S5[k]; ax.fill_between([14, 20], [r['central']-r['stat']]*2, [r['central']+r['stat']]*2, color=GREEN, alpha=0.25, lw=0)
    ax.plot([14, 20], [r['central']]*2, color=GREEN, lw=1.4, label='final value (statistical error)')
    ax.plot([14.5, 14.5], [r['lo'], r['hi']], color=ORANGE, lw=2.2, solid_capstyle='butt', label=r'bracket at $t$=14, central endpoints')
    ax.plot([14.2, 14.8], [r['lo']]*2, color=ORANGE, lw=1.2); ax.plot([14.2, 14.8], [r['hi']]*2, color=ORANGE, lw=1.2)
    ax.set_title(f'$m_\\pi$ = {mpi:.0f} MeV', loc='left', fontsize=9.5, color=INK); ax.set_xlabel('$t/a$'); clean(ax)
    ax.set_xlim(5.5, 22.5); ax.set_ylim(0.8, 5.8)
    ax.text(17, 0.95, 'production window', ha='center', fontsize=7.5, color=INK2)
axs[0].set_ylabel(r'$\beta_M^{\,n}$ ($10^{-4}$ fm$^3$)')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=7.5, loc='outside lower center', ncol=3)
fig.savefig('fig6_beta_t.pdf', metadata={'CreationDate': None}); fig.savefig('fig6_beta_t.png', dpi=110)
