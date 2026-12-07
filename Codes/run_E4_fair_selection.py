import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orn_structured_models as M
from lifelines import CoxPHFitter
CSV = 'TTE_ORN_data_Figshare.csv'
OUT = 'results'
TH, SEED, SIZES, REPS = (60.0, 42, [50, 100, 200, 400, 790], 20)
df, tcol, ecol, pcts, dcols, vcols, clin = M.load(CSV, M.CONFIG)
SPARSE = {k: clin[k] for k in ('dental_extraction', 'gender')}
dev, hold = M.train_test_split(df, test_size=0.3, stratify=df[ecol], random_state=SEED)
t_h, e_h = (hold[tcol].values.astype(float), hold[ecol].values)

def select_dose(sub):
    best, bll = (None, -np.inf)
    for c in dcols:
        d = pd.DataFrame({'x': (sub[c] - sub[c].mean()) / (sub[c].std() + 1e-09), 'T': sub[tcol], 'E': sub[ecol]})
        try:
            ll = CoxPHFitter(penalizer=0.01).fit(d, 'T', 'E').log_likelihood_
        except Exception:
            continue
        if ll > bll:
            best, bll = (c, ll)
    return best
rng = np.random.default_rng(SEED)
rows = []
for n in SIZES:
    for r in range(REPS if n < len(dev) else 1):
        sub = dev.sample(n=min(n, len(dev)), random_state=int(rng.integers(1000000000.0)))
        if sub[ecol].sum() < 3:
            continue
        c = select_dose(sub)
        Ztr, Zte = M.clinical_design(sub, hold, SPARSE)
        mu, sd = (sub[c].mean(), sub[c].std() + 1e-09)
        Xtr = pd.concat([((sub[[c]] - mu) / sd).reset_index(drop=True), Ztr.reset_index(drop=True)], axis=1)
        Xte = pd.concat([((hold[[c]] - mu) / sd).reset_index(drop=True), Zte.reset_index(drop=True)], axis=1)
        try:
            risk = M.fit_cox(Xtr, sub[tcol].values.astype(float), sub[ecol].values, Xte, TH)[1]
            s = M.evaluate('Cox sparse, dose metric selected in-sample', sub[tcol].values.astype(float), sub[ecol].values, t_h, e_h, risk, TH)
        except Exception:
            s = {'model': 'Cox sparse, dose metric selected in-sample', 'C_index': np.nan}
        s.update(n_train=n, rep=r, selected=c)
        rows.append(s)
    print('n', n, 'done', flush=True)
e4 = pd.DataFrame(rows)
e4.to_csv(f'{OUT}/E4_fair_selection.csv', index=False)
e2 = pd.read_csv(f'{OUT}/E2_learning_curve.csv')
both = pd.concat([e2, e4])
keep = ['Physics-only LKB (flat prior)', 'Physics-only LKB (Burman prior)', 'Sparse grey-box (Burman prior)', 'Cox sparse (D25+dental+gender)', 'Cox sparse, dose metric selected in-sample', 'Cox full (27 D_x% + 8 clinical)']
tab = both[both.model.isin(keep)].groupby(['n_train', 'model']).agg(C=('C_index', 'mean'), C_sd=('C_index', 'std'), AUC=('AUC@60m', 'mean'), Brier=('Brier@60m', 'mean')).round(3)
print(tab.to_string())
print('\nselected dose metric frequency by n:')
print(e4.groupby('n_train')['selected'].agg(lambda s: s.value_counts().head(4).to_dict()).to_string())
a = e2[e2.model == 'Physics-only LKB (flat prior)'].set_index(['n_train', 'rep'])['C_index']
b = e4.set_index(['n_train', 'rep'])['C_index']
d = (a - b).dropna().groupby(level=0).agg(['mean', 'std', lambda x: (x > 0).mean()])
d.columns = ['mean dC', 'sd', 'P(physics better)']
print('\nPaired dC (physics-only flat prior minus Cox in-sample selection):\n', d.round(3).to_string())
d.to_csv(f'{OUT}/E4_paired_delta.csv')
