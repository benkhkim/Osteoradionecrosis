import os
os.makedirs('figures', exist_ok=True)
import glob
import matplotlib
import pandas as pd
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = 'results'
OUT = 'figures'
TH = 60
e2 = pd.read_csv(f'{R}/E2_learning_curve.csv')
e2['model'] = e2['model'].str.replace('Physics-only LKB', 'Dose-only LKB', regex=False)
style = {'Dose-only LKB (Burman prior)': ('tab:green', '-'), 'Dose-only LKB (flat prior)': ('tab:green', '--'), 'Sparse grey-box (Burman prior)': ('tab:orange', '-'), 'Sparse grey-box (flat prior)': ('tab:orange', '--'), 'Full grey-box (Burman prior)': ('tab:red', ':'), 'Cox sparse (D25+dental+gender)': ('tab:blue', '-'), 'Cox full (27 D_x% + 8 clinical)': ('tab:blue', ':')}
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for i, (met, lab) in enumerate([('C_index', 'C-index'), (f'AUC@{TH}m', 'AUC, 60 months'), (f'Brier@{TH}m', 'Brier score, 60 months')]):
    for name, g in e2.groupby('model'):
        if name not in style:
            continue
        m = g.groupby('n_train')[met].agg(['mean', 'std'])
        c, ls = style[name]
        ax[i].errorbar(m.index * (1 + 0.02 * list(style).index(name)), m['mean'], yerr=m['std'], color=c, ls=ls, marker='o', ms=4, capsize=2, label=name)
    ax[i].set(xscale='log', xlabel='Training patients', ylabel=lab)
    ax[i].set_title('abc'[i], loc='left', fontweight='bold')
ax[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(f'{OUT}/FigS1.png', dpi=150)
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/S5_dca_repeated/dca_split_*.csv'))])
d['model'] = d['model'].str.replace('PIML-', 'RS-', regex=False)
g = d.groupby(['model', 'threshold']).agg(nb=('net_benefit', 'mean'), nb_min=('net_benefit', 'min'), nb_max=('net_benefit', 'max'), treat_all=('treat_all', 'mean')).reset_index()
fig, ax = plt.subplots(figsize=(6.5, 4.6))
cols = {'A RS-CV': 'tab:purple', 'B RS-gEUD': 'tab:green', 'C Cox-selected': 'tab:blue', 'D Cox-D25%': 'tab:cyan'}
for m, c in cols.items():
    s = g[g.model == m]
    ax.plot(s.threshold, s.nb, color=c, lw=1.8, label=m)
    if m == 'A RS-CV':
        ax.fill_between(s.threshold, s.nb_min, s.nb_max, color=c, alpha=0.15, label='A: range over 10 splits')
ta = g.groupby('threshold')['treat_all'].first()
ax.plot(ta.index, ta.values, color='gray', lw=1.2, label='treat all')
ax.axhline(0, color='k', lw=0.8, label='treat none')
ax.set(xlim=(0.02, 0.4), ylim=(-0.02, 0.16), xlabel='Threshold probability (5-year ORN risk)', ylabel='Net benefit')
ax.legend(fontsize=7.5)
plt.tight_layout()
plt.savefig(f'{OUT}/FigS4.png', dpi=200)
print('ok')
