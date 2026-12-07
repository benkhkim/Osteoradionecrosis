import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orn_structured_models as M
from lifelines import CoxPHFitter
CSV = 'TTE_ORN_data_Figshare.csv'
OUT = 'results'
TH, SEED, SIZES, REPS = (60.0, 42, [50, 100, 200, 400, 790], 20)
N_GRID = np.exp(np.linspace(np.log(0.03), np.log(2.0), 15))
FLAT = M.CONFIG['prior']
df, tcol, ecol, pcts, dcols, vcols, clin = M.load(CSV, M.CONFIG)
SPARSE = {k: clin[k] for k in ('dental_extraction', 'gender')}
dev, hold = M.train_test_split(df, test_size=0.3, stratify=df[ecol], random_state=SEED)
t_h, e_h = (hold[tcol].values.astype(float), hold[ecol].values)
PEN_MODE = os.environ.get('PEN_MODE', 'fixed')
PEN_GRID = [0.001, 0.01, 0.05, 0.1, 0.5]
if PEN_MODE == 'tuned':
    OUT = OUT + '/E5b_tuned_penalty'
    os.makedirs(OUT, exist_ok=True)

def tune_pen(d):
    from sklearn.model_selection import StratifiedKFold
    k = min(5, int(d['E'].sum()))
    if k < 2:
        return 0.1
    best, bs = (0.1, -np.inf)
    for pen in PEN_GRID:
        sc = []
        for itr, iva in StratifiedKFold(k, shuffle=True, random_state=0).split(d, d['E']):
            try:
                c = CoxPHFitter(penalizer=pen).fit(d.iloc[itr], 'T', 'E')
                sc.append(c.score(d.iloc[iva], scoring_method='log_likelihood'))
            except Exception:
                sc.append(-np.inf)
        if np.mean(sc) > bs:
            best, bs = (pen, np.mean(sc))
    return best

def cox_fit_predict(Xtr, ttr, etr, Xte, pen=0.1):
    d = Xtr.copy()
    d['T'], d['E'] = (ttr, etr)
    if PEN_MODE == 'tuned':
        pen = tune_pen(d)
    c = CoxPHFitter(penalizer=pen).fit(d, 'T', 'E')
    return (c, 1 - c.predict_survival_function(Xte, times=[TH]).values.ravel())

def geud_cox(sub, te, Ztr, Zte, with_clin):
    dtr, w = M.dvh_bins_from_quantiles(sub[dcols].values.astype(float), pcts)
    dte, _ = M.dvh_bins_from_quantiles(te[dcols].values.astype(float), pcts)
    ttr, etr = (sub[tcol].values.astype(float), sub[ecol].values)
    best = (-np.inf, None)
    for n in N_GRID:
        g = M.geud(dtr, w, n)
        mu, sd = (g.mean(), g.std() + 1e-09)
        X = pd.DataFrame({'geud': (g - mu) / sd})
        if with_clin:
            X = pd.concat([X, Ztr.reset_index(drop=True)], axis=1)
        X['T'], X['E'] = (ttr, etr)
        try:
            ll = CoxPHFitter(penalizer=0.1).fit(X, 'T', 'E').log_likelihood_
        except Exception:
            continue
        if ll > best[0]:
            best = (ll, n)
    n = best[1]
    g_tr, g_te = (M.geud(dtr, w, n), M.geud(dte, w, n))
    mu, sd = (g_tr.mean(), g_tr.std() + 1e-09)
    Xtr, Xte = (pd.DataFrame({'geud': (g_tr - mu) / sd}), pd.DataFrame({'geud': (g_te - mu) / sd}))
    if with_clin:
        Xtr = pd.concat([Xtr, Ztr.reset_index(drop=True)], axis=1)
        Xte = pd.concat([Xte, Zte.reset_index(drop=True)], axis=1)
    return (cox_fit_predict(Xtr, ttr, etr, Xte)[1], n)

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

def cox_sparse(sub, te, Ztr, Zte, dose_col):
    mu, sd = (sub[dose_col].mean(), sub[dose_col].std() + 1e-09)
    Xtr = pd.concat([((sub[[dose_col]] - mu) / sd).reset_index(drop=True), Ztr.reset_index(drop=True)], axis=1)
    Xte = pd.concat([((te[[dose_col]] - mu) / sd).reset_index(drop=True), Zte.reset_index(drop=True)], axis=1)
    return cox_fit_predict(Xtr, sub[tcol].values.astype(float), sub[ecol].values, Xte)[1]

def all_models(sub, te):
    dtr, w = M.dvh_bins_from_quantiles(sub[dcols].values.astype(float), pcts)
    dte, _ = M.dvh_bins_from_quantiles(te[dcols].values.astype(float), pcts)
    Ztr, Zte = M.clinical_design(sub, te, SPARSE)
    ttr, etr = (sub[tcol].values.astype(float), sub[ecol].values)
    out, info = ({}, {})
    m = M.LKBCure(FLAT, kappa=1000.0, use_clinical=False).fit(dtr, w, Ztr.values[:, :0], ttr, etr)
    out['LKB-cure physics-only'] = m.risk(dte, w, Zte.values[:, :0], TH)
    info['n_LKBcure'] = m.params_['n']
    m = M.LKBCure(FLAT, M.CONFIG['beta_sd'], kappa=1000.0).fit(dtr, w, Ztr.values, ttr, etr)
    out['LKB-cure grey-box (+dental,gender)'] = m.risk(dte, w, Zte.values, TH)
    info['n_grey'] = m.params_['n']
    for with_clin, name in [(False, 'gEUD-Cox physics-only'), (True, 'gEUD-Cox (+dental,gender)')]:
        try:
            r, n = geud_cox(sub, te, Ztr, Zte, with_clin)
            out[name] = r
            info[f'n_{name}'] = n
        except Exception:
            out[name] = None
    sel = select_dose(sub)
    info['selected'] = sel
    for col, name in [(sel, 'Cox in-sample D_x% (+dental,gender)'), ('D25%', 'Cox D25% (+dental,gender) [author-selected]')]:
        try:
            out[name] = cox_sparse(sub, te, Ztr, Zte, col)
        except Exception:
            out[name] = None
    return (out, info)

def calib(t, e, risk):
    obs = 1 - M.km(t, e)(TH)[0]
    oe = obs / risk.mean()
    x = np.log(-np.log(np.clip(1 - risk, 1e-09, 1 - 1e-09)))
    d = pd.DataFrame({'x': x, 'T': t, 'E': e})
    try:
        slope = CoxPHFitter(penalizer=0.0).fit(d, 'T', 'E').params_['x']
    except Exception:
        slope = np.nan
    return (float(oe), float(slope))

def dca(t, e, risk, thresholds):
    N = len(t)
    S_all = M.km(t, e)(TH)[0]
    rows = []
    for pt in thresholds:
        pos = risk >= pt
        if pos.sum() == 0:
            nb = 0.0
        else:
            S_pos = M.km(t[pos], e[pos])(TH)[0]
            p = pos.mean()
            nb = (1 - S_pos) * p - S_pos * p * pt / (1 - pt)
        treat_all = 1 - S_all - S_all * pt / (1 - pt)
        rows.append({'threshold': pt, 'net_benefit': nb, 'treat_all': treat_all})
    return pd.DataFrame(rows)
t0 = time.time()
rng = np.random.default_rng(SEED)
PLAN = []
for n in SIZES:
    for r in range(REPS if n < len(dev) else 1):
        PLAN.append((n, r, int(rng.integers(1000000000.0))))
ONLY = os.environ.get('ONLY_SIZES')
RUN_SIZES = [int(x) for x in ONLY.split(',')] if ONLY else SIZES
rows, full_preds, full_info = ([], None, None)
for n, r, seed in [] if os.environ.get('COMBINE') == '1' else PLAN:
    if n not in RUN_SIZES:
        continue
    sub = dev.sample(n=min(n, len(dev)), random_state=seed)
    if sub[ecol].sum() < 3:
        continue
    preds, info = all_models(sub, hold)
    for name, risk in preds.items():
        if risk is None or np.isnan(risk).any():
            rows.append({'model': name, 'n_train': n, 'rep': r, 'failed': 1})
            continue
        s_ = M.evaluate(name, sub[tcol].values.astype(float), sub[ecol].values, t_h, e_h, risk, TH)
        s_['O/E'], s_['cal_slope'] = calib(t_h, e_h, risk)
        s_.update(n_train=n, rep=r, failed=0, **{k: v for k, v in info.items()})
        rows.append(s_)
    if n == 790:
        full_preds, full_info = (preds, info)
print(f'sizes {RUN_SIZES} done ({time.time() - t0:.0f}s)', flush=True)
if ONLY:
    pd.DataFrame(rows).to_csv(f'{OUT}/E5_part_{ONLY.replace(',', '_')}.csv', index=False)
    import pickle
    pickle.dump((full_preds, full_info), open(f'{OUT}/E5_part_{ONLY.replace(',', '_')}.pkl', 'wb'))
    sys.exit(0)
if os.environ.get('COMBINE') == '1':
    import glob, pickle
    rows = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{OUT}/E5_part_*.csv'))]).to_dict('records')
    for f in glob.glob(f'{OUT}/E5_part_*.pkl'):
        fp, fi = pickle.load(open(f, 'rb'))
        if fp is not None:
            full_preds, full_info = (fp, fi)
e5 = pd.DataFrame(rows)
e5.to_csv(f'{OUT}/E5_learning_curve_calibration.csv', index=False)
print('\n=== E5 learning curve: discrimination and calibration (hold-out) ===')
tab = e5[e5.failed == 0].groupby(['n_train', 'model']).agg(C=('C_index', 'mean'), C_sd=('C_index', 'std'), AUC=('AUC@60m', 'mean'), Brier=('Brier@60m', 'mean'), OE=('O/E', 'mean'), slope=('cal_slope', 'mean'), slope_sd=('cal_slope', 'std')).round(3)
print(tab.to_string())
tab.to_csv(f'{OUT}/E5_summary_table.csv')
print('\nlearned n (mean over reps):')
ncols = [c for c in e5.columns if c.startswith('n_')]
print(e5.groupby('n_train')[ncols].mean().round(3).to_string())
print('\n=== Full development set (n=790): calibration with 95% bootstrap CI ===')
brng = np.random.default_rng(7)
cal_rows = []
for name, risk in full_preds.items():
    oe, sl = calib(t_h, e_h, risk)
    bs = []
    for _ in range(300):
        i = brng.integers(0, len(t_h), len(t_h))
        bs.append(calib(t_h[i], e_h[i], risk[i]))
    bs = np.array(bs)
    cal_rows.append({'model': name, 'O/E': oe, 'O/E_lo': np.nanquantile(bs[:, 0], 0.025), 'O/E_hi': np.nanquantile(bs[:, 0], 0.975), 'slope': sl, 'slope_lo': np.nanquantile(bs[:, 1], 0.025), 'slope_hi': np.nanquantile(bs[:, 1], 0.975)})
cal = pd.DataFrame(cal_rows)
print(cal.round(3).to_string(index=False))
cal.to_csv(f'{OUT}/E5_full_calibration.csv', index=False)
thr = np.round(np.arange(0.02, 0.41, 0.01), 2)
dcas = {name: dca(t_h, e_h, risk, thr) for name, risk in full_preds.items()}
dca_tab = pd.DataFrame({'threshold': thr, 'treat_all': dcas[list(dcas)[0]]['treat_all'].values, **{k: v['net_benefit'].values for k, v in dcas.items()}})
dca_tab.to_csv(f'{OUT}/E5_DCA.csv', index=False)
print('\n=== DCA net benefit at selected thresholds (treat-none = 0) ===')
print(dca_tab[dca_tab.threshold.isin([0.05, 0.1, 0.15, 0.2, 0.25, 0.3])].round(4).to_string(index=False))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
col = {'LKB-cure physics-only': ('tab:green', '-'), 'LKB-cure grey-box (+dental,gender)': ('tab:orange', '-'), 'gEUD-Cox physics-only': ('tab:green', '--'), 'gEUD-Cox (+dental,gender)': ('tab:orange', '--'), 'Cox in-sample D_x% (+dental,gender)': ('tab:blue', '-'), 'Cox D25% (+dental,gender) [author-selected]': ('tab:blue', ':')}
fig, ax = plt.subplots(1, 4, figsize=(22, 4.8))
ok = e5[e5.failed == 0]
for name, g in ok.groupby('model'):
    c, ls = col[name]
    for j, met in enumerate(['C_index', 'cal_slope']):
        m = g.groupby('n_train')[met].agg(['mean', 'std'])
        ax[j].errorbar(m.index, m['mean'], yerr=m['std'], color=c, ls=ls, marker='o', ms=4, capsize=2, label=name)
ax[0].set(xscale='log', xlabel='training patients', ylabel='C-index', title='A. Discrimination (hold-out)')
ax[1].axhline(1, color='k', lw=0.8)
ax[1].set(xscale='log', xlabel='training patients', ylabel='calibration slope', title='B. Calibration slope (ideal = 1)')
ax[0].legend(fontsize=7)
for name, risk in full_preds.items():
    ct = M.calibration_table(t_h, e_h, risk, TH, bins=5)
    c, ls = col[name]
    ax[2].plot(ct['pred'], ct['obs_KM'], marker='o', color=c, ls=ls, label=name)
ax[2].plot([0, 0.45], [0, 0.45], 'k--', lw=0.8)
ax[2].set(xlabel='predicted 60-m risk', ylabel='observed (1-KM)', title='C. Calibration, n_train=790')
ax[3].plot(thr, dca_tab['treat_all'], color='gray', label='treat all')
ax[3].axhline(0, color='k', lw=0.8, label='treat none')
for name in dcas:
    c, ls = col[name]
    ax[3].plot(thr, dca_tab[name], color=c, ls=ls, label=name)
ax[3].set(ylim=(-0.02, 0.12), xlabel='threshold probability (60 m)', ylabel='net benefit', title='D. Decision curve, n_train=790')
plt.tight_layout()
plt.savefig(f'{OUT}/fig_E5_ablation_calibration_dca.png', dpi=150)
json.dump({k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in full_info.items()}, open(f'{OUT}/E5_full_info.json', 'w'), indent=1)
print(f'\n[done] {time.time() - t0:.0f}s')
