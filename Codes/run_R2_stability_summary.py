import glob
import numpy as np
import pandas as pd
E7 = 'results/E7_robustness'
OUT = 'results/R2_revision'
NAMES = {'DV grey flat': 'A RS-CV', 'gEUD grey flat': 'B RS-gEUD', 'Cox in-sample': 'C Cox-selected', 'Cox D25 (author)': 'D Cox-D25%'}
d = pd.concat((pd.read_csv(f) for f in sorted(glob.glob(f'{E7}/E7_split_*.csv'))))
d = d[(d.failed == 0) & d.model.isin(NAMES) & (d.n_train < 790)].copy()
d['model'] = d.model.map(NAMES)
rows = []
for (n, m), g in d.groupby(['n_train', 'model']):
    c = g.C_index
    rows.append({'n_train': n, 'model': m, 'training sets': len(c), 'mean C': round(c.mean(), 3), 'SD C': round(c.std(), 3), '5th percentile C': round(c.quantile(0.05), 3), 'share C < 0.65': round((c < 0.65).mean(), 3), 'share C < 0.60': round((c < 0.6).mean(), 3)})
perf = pd.DataFrame(rows)
sel = d[d.model == 'A RS-CV'].drop_duplicates(['split', 'n_train', 'rep'])
srows = []
for n, g in sel.groupby('n_train'):
    for col, lab in [('cox_selected', 'C: selected DVH point'), ('v_flat', 'A: learned v')]:
        vc = g[col].value_counts(normalize=True)
        vals = g[col].str.strip('D%').astype(float)
        srows.append({'n_train': n, 'quantity': lab, 'distinct values': g[col].nunique(), 'most frequent': f'{vc.index[0]} ({100 * vc.iloc[0]:.0f}%)', 'IQR (% volume)': f'{vals.quantile(0.25):.1f}-{vals.quantile(0.75):.1f}', 'range (% volume)': f'{vals.min():.1f}-{vals.max():.1f}'})
selt = pd.DataFrame(srows)
perf.to_csv(f'{OUT}/R2_small_sample_risk.csv', index=False)
selt.to_csv(f'{OUT}/R2_dose_metric_selection.csv', index=False)
with pd.option_context('display.width', 250, 'display.max_columns', 20):
    print(perf.to_string(index=False))
    print()
    print(selt.to_string(index=False))
