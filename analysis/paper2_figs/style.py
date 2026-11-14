import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
INK, INK2, GRID, SURF = '#1f1f1e', '#5f5e5a', '#e4e3df', '#ffffff'
BLUE, ORANGE, GREEN, GOLD, GRAY = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#8a8985'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.8, 'mathtext.fontset': 'dejavusans'})
def clean(ax, grid='y'):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    if grid: ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
