import glob
import os
import sys
import time
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
src = open(f'{HERE}/run_E7_robustness_splits.py').read()
exec(src[:src.index("if os.environ.get('COMBINE') != '1':")])
from sklearn.model_selection import StratifiedKFold
from scipy import stats
OUT = f'{HERE}/results/R1_revision/disjoint_folds'
os.makedirs(OUT, exist_ok=True)
K, R, NS, SEED = (5, 10, [50, 100, 200], 2026)
NAMES = {'DV grey flat': 'A', 'gEUD grey flat': 'B', 'Cox in-sample': 'C', 'Cox D25 (author)': 'D'}

def models_abcd(sub, te):
    Ztr, Zte = M.clinical_design(sub, te, SPARSE)
    t, e = (sub[tcol].values.astype(float), sub[ecol].values)
    out = {}
    out['DV grey flat'], _ = fit_dv(sub, te, Ztr, Zte, True, FLAT, 1000.0)
    dtr, w = M.dvh_bins_from_quantiles(sub[dcols].values.astype(float), pcts)
    dte, _ = M.dvh_bins_from_quantiles(te[dcols].values.astype(float), pcts)
    out['gEUD grey flat'] = M.LKBCure(FLAT, M.CONFIG['beta_sd'], kappa=1000.0).fit(dtr, w, Ztr.values, t, e).risk(dte, w, Zte.values, TH)
    sel = select_dose(sub)
    for col, name in [(sel, 'Cox in-sample'), ('D25%', 'Cox D25 (author)')]:
        try:
            out[name] = cox_sparse(sub, te, Ztr, Zte, col)
        except Exception:
            out[name] = None
    return out
folds = list(StratifiedKFold(K, shuffle=True, random_state=SEED).split(df, df[ecol]))
if os.environ.get('COMBINE') != '1':
    k = int(os.environ['FOLD'])
    t0 = time.time()
    tr_idx, te_idx = folds[k]
    pool, test = (df.iloc[tr_idx], df.iloc[te_idx])
    rng = np.random.default_rng(SEED + k)
    preds = {}
    for n in NS:
        for r in range(R):
            sub = pool.sample(n=n, random_state=int(rng.integers(1000000000.0)))
            if sub[ecol].sum() < 3:
                continue
            for name, risk in models_abcd(sub, test).items():
                if risk is not None and (not np.isnan(risk).any()):
                    preds[f'{NAMES[name]}|{n}|{r}'] = risk
    pd.DataFrame(preds, index=test.index).to_csv(f'{OUT}/pred_fold_{k}.csv')
    print(f'fold {k}: {len(test)} test patients, {int(test[ecol].sum())} events, {time.time() - t0:.0f}s')
    sys.exit(0)
rng = np.random.default_rng(1)
rows, fold_means = ([], [])
for k in range(K):
    p = pd.read_csv(f'{OUT}/pred_fold_{k}.csv', index_col=0)
    te = df.loc[p.index]
    t, e = (te[tcol].values.astype(float), te[ecol].values)
    boots = [rng.integers(0, len(te), len(te)) for _ in range(1000)]
    for a, b in [('A', 'C'), ('B', 'C'), ('A', 'D'), ('A', 'B')]:
        for n in NS:
            reps = [r for r in range(R) if f'{a}|{n}|{r}' in p and f'{b}|{n}|{r}' in p]
            pa = np.array([p[f'{a}|{n}|{r}'].values for r in reps])
            pb = np.array([p[f'{b}|{n}|{r}'].values for r in reps])
            d = np.array([M.harrell_c(t, e, pa[i]) - M.harrell_c(t, e, pb[i]) for i in range(len(reps))])
            bt = [np.mean([M.harrell_c(t[ix], e[ix], pa[i][ix]) - M.harrell_c(t[ix], e[ix], pb[i][ix]) for i in range(len(reps))]) for ix in boots[:200]]
            fold_means.append({'comparison': f'{a} - {b}', 'n_train': n, 'fold': k, 'mean': d.mean(), 'var_train': d.var(ddof=1) / len(d), 'var_test': np.var(bt, ddof=1), 'prop_pos': (d > 0).mean(), 'R': len(d)})
fm = pd.DataFrame(fold_means)
fm.to_csv(f'{OUT}/fold_level.csv', index=False)
for (c, n), g in fm.groupby(['comparison', 'n_train'], sort=False):
    m = g['mean'].mean()
    t1 = stats.ttest_1samp(g['mean'], 0)
    se = np.sqrt((g.var_train + g.var_test).sum()) / len(g)
    z = m / se
    rows.append({'comparison': c, 'n_train': n, 'mean dC': round(m, 4), 'folds with mean > 0': f"{int((g['mean'] > 0).sum())}/{len(g)}", 'prop draws > 0': round(g.prop_pos.mean(), 2), 'p (t-test of 5 fold means)': t1.pvalue, 'SE (train+test)': round(se, 4), '95% CI': f'{m - 1.96 * se:+.3f} to {m + 1.96 * se:+.3f}', 'p (z, train+test variance)': 2 * stats.norm.sf(abs(z))})
res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/summary.csv', index=False)
with pd.option_context('display.width', 250, 'display.max_columns', 20, 'display.float_format', '{:.3g}'.format):
    print(res.to_string(index=False))
