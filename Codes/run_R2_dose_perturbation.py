import glob
import os
import sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(f'{HERE}/run_R1_disjoint_folds.py').read()
exec(src[:src.rindex("if os.environ.get('COMBINE') != '1':")])
OUT2 = f'{HERE}/results/R2_revision/dose_perturbation'
os.makedirs(OUT2, exist_ok=True)
SCEN = {'up10': 1.1, 'down10': 0.9, 'up20': 1.2, 'down20': 0.8, 'rand20': None}
NS2 = [50, 100]
PAIRS = [('A', 'C'), ('B', 'C'), ('A', 'D')]
if os.environ.get('COMBINE') != '1':
    scen, rep = (os.environ['SCEN'], int(os.environ['REP']))
    rng_s = np.random.default_rng(10000 + 97 * rep + list(SCEN).index(scen))
    subset = rng_s.choice(df.index.values, 78, replace=False)
    dfp = df.copy()
    f = SCEN[scen]
    fac = np.full(len(subset), f) if f is not None else rng_s.uniform(0.8, 1.2, len(subset))
    dfp.loc[subset, dcols] = dfp.loc[subset, dcols].values * fac[:, None]
    rows = []
    for k in range(K):
        tr_idx, te_idx = folds[k]
        pool, test = (dfp.iloc[tr_idx], dfp.iloc[te_idx])
        t, e = (test[tcol].values.astype(float), test[ecol].values)
        rng = np.random.default_rng(SEED + k)
        for n in NS:
            for r in range(R):
                sub = pool.sample(n=n, random_state=int(rng.integers(1000000000.0)))
                if n not in NS2 or sub[ecol].sum() < 3:
                    continue
                risks = {NAMES[m]: v for m, v in models_abcd(sub, test).items()}
                c = {m: M.harrell_c(t, e, v) if v is not None and (not np.isnan(v).any()) else np.nan for m, v in risks.items()}
                rows.append({'scenario': scen, 'rep': rep, 'fold': k, 'n_train': n, 'draw': r, **c})
    pd.DataFrame(rows).to_csv(f'{OUT2}/{scen}_{rep}.csv', index=False)
    print(scen, rep, 'done')
    sys.exit(0)
base = []
for k in range(K):
    p = pd.read_csv(f'{OUT}/pred_fold_{k}.csv', index_col=0)
    te = df.loc[p.index]
    t, e = (te[tcol].values.astype(float), te[ecol].values)
    for n in NS2:
        for r in range(R):
            if f'A|{n}|{r}' in p:
                base.append({'fold': k, 'n_train': n, 'draw': r, **{m: M.harrell_c(t, e, p[f'{m}|{n}|{r}'].values) for m in 'ABCD'}})
base = pd.DataFrame(base)

def summarise(d):
    out = {}
    for a, b in PAIRS:
        x = (d[a] - d[b]).groupby([d.fold]).mean()
        out[f'{a}-{b}'] = x.mean()
    return out
rows = []
for n in NS2:
    b0 = summarise(base[base.n_train == n])
    rows.append({'scenario': 'none (original data)', 'n_train': n, **{f'dC {k}': round(v, 4) for k, v in b0.items()}})
    allp = pd.concat((pd.read_csv(f) for f in glob.glob(f'{OUT2}/*_*.csv')))
    for scen in SCEN:
        s = allp[(allp.scenario == scen) & (allp.n_train == n)]
        per = pd.DataFrame([summarise(g) for _, g in s.groupby('rep')])
        row = {'scenario': scen, 'n_train': n, 'subsets': len(per)}
        for col in per:
            row[f'dC {col}'] = round(per[col].mean(), 4)
            row[f'range {col}'] = f'{per[col].min():+.4f} to {per[col].max():+.4f}'
            row[f'subsets with dC<=0 {col}'] = int((per[col] <= 0).sum())
        rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(f'{HERE}/results/R2_revision/R2_dose_perturbation.csv', index=False)
with pd.option_context('display.width', 300, 'display.max_columns', 30):
    print(res[['scenario', 'n_train'] + [c for c in res.columns if 'A-C' in c or 'B-C' in c]].to_string(index=False))
