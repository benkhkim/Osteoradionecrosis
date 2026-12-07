import glob
import os
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy import stats
CSV = 'TTE_ORN_data_Figshare.csv'
E7 = 'results/E7_robustness'
OUT = 'results/R1_revision'
os.makedirs(OUT, exist_ok=True)
TH = 60.0
N_DEV, N_HOLD = (790, 339)
df = pd.read_csv(CSV)
t = df['Time to event'].astype(float).values
e = df['ORN status'].astype(int).values
n, E, PT = (len(df), int(e.sum()), float(t.sum()))
rate, meanfup = (E / PT, float(t.mean()))
X = pd.DataFrame({'D30': (df['D30%'] - df['D30%'].mean()) / df['D30%'].std(), 'extraction': df['Pre-RT dental extractions'].astype(float), 'male': (df['Gender'] == 'Male').astype(float), 'T': t, 'E': e})
cph = CoxPHFitter().fit(X, 'T', 'E')
LR = float(cph.log_likelihood_ratio_test().test_statistic)
r2cs_data = 1 - np.exp(-LR / n)
epp_unit = rate * meanfup
max_r2cs = 1 - np.exp(2 * epp_unit * (np.log(epp_unit) - 1))

def riley_surv(r2cs, P, S=0.9, delta=0.05):
    n1 = int(np.ceil(P / ((S - 1) * np.log(1 - r2cs / S))))
    S2 = r2cs / (r2cs + delta * max_r2cs)
    n2 = int(np.ceil(P / ((S2 - 1) * np.log(1 - r2cs / S2))))
    N = max(n1, n2)
    pt = meanfup * N
    se = np.sqrt(1 / (rate * pt))
    risk = 1 - np.exp(-rate * TH)
    lo = 1 - np.exp(-np.exp(np.log(rate) - 1.96 * se) * TH)
    hi = 1 - np.exp(-np.exp(np.log(rate) + 1.96 * se) * TH)
    ev = N * rate * meanfup
    return {'n crit1': n1, 'n crit2': n2, 'required n': N, 'required events': int(np.ceil(ev)), 'events per parameter': round(ev / P, 1), '60-mo risk': round(risk, 3), '95% CI of 60-mo risk at required n': f'{lo:.3f}-{hi:.3f}'}
rows = []
for label, r2 in [('conservative (15% of max R2_CS)', 0.15 * max_r2cs), ('cohort-derived (apparent)', r2cs_data)]:
    for P in (3, 29):
        rows.append({'anticipated R2_CS': f'{label}: {r2:.3f}', 'parameters': P, **riley_surv(r2, P)})
ss = pd.DataFrame(rows)
ss.to_csv(f'{OUT}/R_a_sample_size.csv', index=False)
with open(f'{OUT}/R_a_inputs.txt', 'w') as f:
    f.write(f'n={n} events={E} person-months={PT:.1f} rate/month={rate:.5f} mean follow-up={meanfup:.2f} timepoint={TH} max R2_CS={max_r2cs:.3f} cohort-derived R2_CS={r2cs_data:.3f} (LR={LR:.1f}, Cox D30%+extraction+male, apparent)\n')
print(open(f'{OUT}/R_a_inputs.txt').read())
print(ss.to_string(index=False))
d = pd.concat((pd.read_csv(f) for f in sorted(glob.glob(f'{E7}/E7_split_*.csv'))))
d = d[d.failed == 0]
p = d.pivot_table(index=['split', 'n_train', 'rep'], columns='model', values='C_index')
NAMES = {'DV grey flat': 'A', 'gEUD grey flat': 'B', 'Cox in-sample': 'C', 'Cox D25 (author)': 'D'}
pairs = [('DV grey flat', 'Cox in-sample'), ('DV grey flat', 'Cox D25 (author)'), ('DV grey flat', 'gEUD grey flat'), ('gEUD grey flat', 'Cox in-sample')]
res = []
for a, b in pairs:
    x = (p[a] - p[b]).rename('d').reset_index()
    for nt, g in x.groupby('n_train'):
        per_split = g.groupby('split')['d'].mean()
        J = len(per_split)
        mbar, s2 = (per_split.mean(), per_split.var(ddof=1))
        t_naive = mbar / np.sqrt(s2 / J)
        t_corr = mbar / np.sqrt((1 / J + N_HOLD / N_DEV) * s2)
        res.append({'comparison': f'{NAMES[a]} - {NAMES[b]}', 'n_train': nt, 'mean dC': round(g['d'].mean(), 3), '2.5%': round(g['d'].quantile(0.025), 3), '97.5%': round(g['d'].quantile(0.975), 3), 'prop > 0': round((g['d'] > 0).mean(), 2), 'splits mean > 0': f'{int((per_split > 0).sum())}/{J}', 'p naive': 2 * stats.t.sf(abs(t_naive), J - 1), 'p corrected': 2 * stats.t.sf(abs(t_corr), J - 1)})
rt = pd.DataFrame(res)
rt.to_csv(f'{OUT}/R_bc_paired_tests.csv', index=False)
with pd.option_context('display.float_format', '{:.3g}'.format, 'display.width', 200):
    print(rt.to_string(index=False))
