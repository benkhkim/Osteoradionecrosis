import os, sys, glob, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orn_structured_models as M
from lifelines import CoxPHFitter
from sklearn.model_selection import StratifiedKFold
CSV = 'TTE_ORN_data_Figshare.csv'
OUT = 'results/E7_robustness'
os.makedirs(OUT, exist_ok=True)
TH, SIZES, REPS, SPLIT_SEEDS = (60.0, [50, 100, 200, 400, 790], 5, list(range(101, 111)))
FLAT = M.CONFIG['prior']
WEAK = {'TD50': (np.log(65.0), 0.3), 'm': (np.log(0.2), 0.5), 'n': (np.log(0.1), 1.0)}
W1 = np.array([1.0])
PEN_GRID = [0.001, 0.01, 0.05, 0.1, 0.5]
df, tcol, ecol, pcts, dcols, vcols, clin = M.load(CSV, M.CONFIG)
SPARSE = {k: clin[k] for k in ('dental_extraction', 'gender')}

def calib(t, e, risk):
    oe = (1 - M.km(t, e)(TH)[0]) / risk.mean()
    d = pd.DataFrame({'x': np.log(-np.log(np.clip(1 - risk, 1e-09, 1 - 1e-09))), 'T': t, 'E': e})
    try:
        sl = CoxPHFitter().fit(d, 'T', 'E').params_['x']
    except Exception:
        sl = np.nan
    return (float(oe), float(sl))

def fit_dv(sub, te, Ztr, Zte, use_clin, prior, kappa):
    t, e = (sub[tcol].values.astype(float), sub[ecol].values)
    Za, Zb = (Ztr.values, Zte.values) if use_clin else (Ztr.values[:, :0], Zte.values[:, :0])
    best = (np.inf, None, None)
    for v, c in zip(pcts, dcols):
        d = np.clip(sub[c].values.astype(float), 0.01, None)[:, None]
        m = M.LKBCure(prior, M.CONFIG['beta_sd'], kappa=kappa, use_clinical=use_clin).fit(d, W1, Za, t, e)
        nlp = m._nlp(m.theta_, d, W1, Za, t, e) + 0.5 * np.log(v / 100 / (1 - v / 100)) ** 2
        if nlp < best[0]:
            best = (nlp, c, m)
    _, c, m = best
    return (m.risk(np.clip(te[c].values.astype(float), 0.01, None)[:, None], W1, Zb, TH), c)

def tune_pen(d):
    k = min(5, int(d['E'].sum()))
    if k < 2:
        return 0.1
    best, bs = (0.1, -np.inf)
    for pen in PEN_GRID:
        sc = []
        for a, b in StratifiedKFold(k, shuffle=True, random_state=0).split(d, d['E']):
            try:
                sc.append(CoxPHFitter(penalizer=pen).fit(d.iloc[a], 'T', 'E').score(d.iloc[b], scoring_method='log_likelihood'))
            except Exception:
                sc.append(-np.inf)
        if np.mean(sc) > bs:
            best, bs = (pen, np.mean(sc))
    return best

def cox_sparse(sub, te, Ztr, Zte, col):
    mu, sd = (sub[col].mean(), sub[col].std() + 1e-09)
    Xtr = pd.concat([((sub[[col]] - mu) / sd).reset_index(drop=True), Ztr.reset_index(drop=True)], axis=1)
    Xte = pd.concat([((te[[col]] - mu) / sd).reset_index(drop=True), Zte.reset_index(drop=True)], axis=1)
    d = Xtr.copy()
    d['T'], d['E'] = (sub[tcol].values.astype(float), sub[ecol].values)
    c = CoxPHFitter(penalizer=tune_pen(d)).fit(d, 'T', 'E')
    return 1 - c.predict_survival_function(Xte, times=[TH]).values.ravel()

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

def models(sub, te):
    Ztr, Zte = M.clinical_design(sub, te, SPARSE)
    t, e = (sub[tcol].values.astype(float), sub[ecol].values)
    out, info = ({}, {})
    out['DV grey flat'], info['v_flat'] = fit_dv(sub, te, Ztr, Zte, True, FLAT, 1000.0)
    out['DV grey weak-prior'], info['v_weak'] = fit_dv(sub, te, Ztr, Zte, True, WEAK, 1.0)
    out['DV physics-only flat'], _ = fit_dv(sub, te, Ztr, Zte, False, FLAT, 1000.0)
    dtr, w = M.dvh_bins_from_quantiles(sub[dcols].values.astype(float), pcts)
    dte, _ = M.dvh_bins_from_quantiles(te[dcols].values.astype(float), pcts)
    out['gEUD grey flat'] = M.LKBCure(FLAT, M.CONFIG['beta_sd'], kappa=1000.0).fit(dtr, w, Ztr.values, t, e).risk(dte, w, Zte.values, TH)
    sel = select_dose(sub)
    info['cox_selected'] = sel
    for col, name in [(sel, 'Cox in-sample'), ('D25%', 'Cox D25 (author)')]:
        try:
            out[name] = cox_sparse(sub, te, Ztr, Zte, col)
        except Exception:
            out[name] = None
    return (out, info)
if os.environ.get('COMBINE') != '1':
    k = int(os.environ['SPLIT'])
    seed = SPLIT_SEEDS[k]
    t0 = time.time()
    dev, hold = M.train_test_split(df, test_size=0.3, stratify=df[ecol], random_state=seed)
    th_, eh_ = (hold[tcol].values.astype(float), hold[ecol].values)
    rng = np.random.default_rng(seed)
    rows = []
    for n in SIZES:
        for r in range(REPS if n < len(dev) else 1):
            sub = dev.sample(n=min(n, len(dev)), random_state=int(rng.integers(1000000000.0)))
            if sub[ecol].sum() < 3:
                continue
            preds, info = models(sub, hold)
            for name, risk in preds.items():
                if risk is None or np.isnan(risk).any():
                    rows.append({'split': k, 'n_train': n, 'rep': r, 'model': name, 'failed': 1})
                    continue
                s = M.evaluate(name, sub[tcol].values.astype(float), sub[ecol].values, th_, eh_, risk, TH)
                s['O/E'], s['cal_slope'] = calib(th_, eh_, risk)
                s.update(split=k, n_train=n, rep=r, failed=0, hold_events=int(eh_.sum()), **info)
                rows.append(s)
    pd.DataFrame(rows).to_csv(f'{OUT}/E7_split_{k}.csv', index=False)
    print(f'split {k} (seed {seed}) done in {time.time() - t0:.0f}s')
    sys.exit(0)
e7 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{OUT}/E7_split_*.csv'))], ignore_index=True)
ok = e7[e7.failed == 0]
print(f'splits: {ok.split.nunique()}, rows: {len(ok)}, failures: {int(e7.failed.sum())}')
tab = ok.groupby(['n_train', 'model']).agg(C=('C_index', 'mean'), C_sd=('C_index', 'std'), AUC=('AUC@60m', 'mean'), Brier=('Brier@60m', 'mean'), OE=('O/E', 'mean'), slope=('cal_slope', 'median'), slope_IQR=('cal_slope', lambda s: s.quantile(0.75) - s.quantile(0.25))).round(3)
print('\n=== pooled over 10 splits x reps ===\n', tab.to_string())
tab.to_csv(f'{OUT}/E7_summary.csv')
piv = ok.pivot_table(index=['split', 'n_train', 'rep'], columns='model', values='C_index')
pairs = [('DV grey flat', 'Cox in-sample'), ('DV grey flat', 'Cox D25 (author)'), ('DV grey flat', 'gEUD grey flat'), ('DV grey weak-prior', 'DV grey flat'), ('DV physics-only flat', 'Cox in-sample')]
rows = []
for a, b in pairs:
    d = (piv[a] - piv[b]).dropna()
    for n, g in d.groupby(level='n_train'):
        split_means = g.groupby(level='split').mean()
        rows.append({'comparison': f'{a} - {b}', 'n_train': n, 'mean_dC': g.mean(), '2.5%': g.quantile(0.025), '97.5%': g.quantile(0.975), 'P(first better)': (g > 0).mean(), 'splits_with_mean>0': f'{(split_means > 0).sum()}/{len(split_means)}'})
pr = pd.DataFrame(rows)
print('\n=== paired dC on identical subsets/hold-outs ===\n', pr.round(3).to_string(index=False))
pr.to_csv(f'{OUT}/E7_paired.csv', index=False)
print('\nselected v (flat) by n:', ok[ok.model == 'DV grey flat'].groupby('n_train')['v_flat'].agg(lambda s: s.value_counts().head(3).to_dict()).to_dict())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sty = {'DV grey flat': ('tab:purple', '-'), 'DV grey weak-prior': ('tab:pink', '-'), 'DV physics-only flat': ('tab:purple', '--'), 'gEUD grey flat': ('tab:green', '-'), 'Cox in-sample': ('tab:blue', '-'), 'Cox D25 (author)': ('tab:blue', ':')}
fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
for name, g in ok.groupby('model'):
    c, ls = sty[name]
    x = list(sty).index(name)
    m = g.groupby('n_train')['C_index'].agg(['mean', 'std'])
    ax[0].errorbar(m.index * (1 + 0.025 * x), m['mean'], yerr=m['std'], color=c, ls=ls, marker='o', ms=4, capsize=2, label=name)
    q = g.groupby('n_train')['cal_slope'].quantile([0.25, 0.5, 0.75]).unstack()
    ax[1].errorbar(q.index * (1 + 0.025 * x), q[0.5], yerr=[q[0.5] - q[0.25], q[0.75] - q[0.5]], color=c, ls=ls, marker='o', ms=4, capsize=2, label=name)
ax[0].set(xscale='log', xlabel='training patients', ylabel='C-index', title='A. Discrimination over 10 hold-out splits (mean +/- SD)')
ax[1].axhline(1, color='k', lw=0.8)
ax[1].set(xscale='log', ylim=(-0.5, 3), xlabel='training patients', ylabel='calibration slope', title='B. Calibration slope (median, IQR)')
ax[0].legend(fontsize=7)
sub = pr[pr.comparison.isin(['DV grey flat - Cox in-sample', 'DV grey flat - Cox D25 (author)', 'DV grey flat - gEUD grey flat'])]
for i, (cmp, g) in enumerate(sub.groupby('comparison')):
    ax[2].errorbar(g.n_train * (1 + 0.03 * i), g.mean_dC, yerr=[g.mean_dC - g['2.5%'], g['97.5%'] - g.mean_dC], marker='o', capsize=3, label=cmp)
ax[2].axhline(0, color='k', lw=0.8)
ax[2].set(xscale='log', xlabel='training patients', ylabel='paired dC (2.5-97.5%)', title='C. Paired differences')
ax[2].legend(fontsize=7)
plt.tight_layout()
plt.savefig(f'{OUT}/fig_E7_robustness.png', dpi=150)
