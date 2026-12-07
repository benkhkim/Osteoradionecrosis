import os, sys, glob, time, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orn_structured_models as M
from lifelines import CoxPHFitter
CSV = 'TTE_ORN_data_Figshare.csv'
OUT = 'results/E6_partial_volume'
os.makedirs(OUT, exist_ok=True)
E5B = 'results/E5b_tuned_penalty'
TH, SEED, SIZES, REPS = (60.0, 42, [50, 100, 200, 400, 790], 20)
V_PRIOR_SD = 1.0
FLAT = M.CONFIG['prior']
df, tcol, ecol, pcts, dcols, vcols, clin = M.load(CSV, M.CONFIG)
SPARSE = {k: clin[k] for k in ('dental_extraction', 'gender')}
dev, hold = M.train_test_split(df, test_size=0.3, stratify=df[ecol], random_state=SEED)
t_h, e_h = (hold[tcol].values.astype(float), hold[ecol].values)
W1 = np.array([1.0])

def fit_dv(sub, te, Ztr, Zte, use_clin):
    ttr, etr = (sub[tcol].values.astype(float), sub[ecol].values)
    Ztr_ = Ztr.values if use_clin else Ztr.values[:, :0]
    Zte_ = Zte.values if use_clin else Zte.values[:, :0]
    best = (np.inf, None, None)
    for v, c in zip(pcts, dcols):
        d = np.clip(sub[c].values.astype(float), 0.01, None)[:, None]
        mdl = M.LKBCure(FLAT, M.CONFIG['beta_sd'], kappa=1000.0, use_clinical=use_clin).fit(d, W1, Ztr_, ttr, etr)
        nlp = mdl._nlp(mdl.theta_, d, W1, Ztr_, ttr, etr)
        lv = np.log(v / 100 / (1 - v / 100))
        nlp += 0.5 * (lv / V_PRIOR_SD) ** 2
        if nlp < best[0]:
            best = (nlp, v, (mdl, c))
    v, (mdl, c) = (best[1], best[2])
    dte = np.clip(te[c].values.astype(float), 0.01, None)[:, None]
    return (mdl.risk(dte, W1, Zte_, TH), v, mdl.params_)

def calib(t, e, risk):
    oe = (1 - M.km(t, e)(TH)[0]) / risk.mean()
    d = pd.DataFrame({'x': np.log(-np.log(np.clip(1 - risk, 1e-09, 1 - 1e-09))), 'T': t, 'E': e})
    try:
        sl = CoxPHFitter().fit(d, 'T', 'E').params_['x']
    except Exception:
        sl = np.nan
    return (float(oe), float(sl))
rng = np.random.default_rng(SEED)
PLAN = [(n, r, int(rng.integers(1000000000.0))) for n in SIZES for r in range(REPS if n < len(dev) else 1)]
ONLY = os.environ.get('ONLY_SIZES')
t0 = time.time()
if os.environ.get('COMBINE') != '1':
    run = [int(x) for x in ONLY.split(',')] if ONLY else SIZES
    rows, full = ([], None)
    for n, r, seed in PLAN:
        if n not in run:
            continue
        sub = dev.sample(n=min(n, len(dev)), random_state=seed)
        if sub[ecol].sum() < 3:
            continue
        Ztr, Zte = M.clinical_design(sub, hold, SPARSE)
        for use_clin, name in [(False, 'LKB-cure D_v physics-only'), (True, 'LKB-cure D_v (+dental,gender)')]:
            risk, v, par = fit_dv(sub, hold, Ztr, Zte, use_clin)
            s = M.evaluate(name, sub[tcol].values.astype(float), sub[ecol].values, t_h, e_h, risk, TH)
            s['O/E'], s['cal_slope'] = calib(t_h, e_h, risk)
            s.update(n_train=n, rep=r, failed=0, v_selected=v, TD50=par['TD50'], m=par['m'])
            rows.append(s)
            if n == 790:
                full = full or {}
                full[name] = risk
    tag = ONLY.replace(',', '_') if ONLY else 'all'
    pd.DataFrame(rows).to_csv(f'{OUT}/E6_part_{tag}.csv', index=False)
    pickle.dump(full, open(f'{OUT}/E6_part_{tag}.pkl', 'wb'))
    print(f'sizes {run} done ({time.time() - t0:.0f}s)')
    sys.exit(0)
e6 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{OUT}/E6_part_*.csv'))])
e5 = pd.read_csv(f'{E5B}/E5_learning_curve_calibration.csv')
keep5 = ['LKB-cure physics-only', 'LKB-cure grey-box (+dental,gender)', 'Cox in-sample D_x% (+dental,gender)', 'Cox D25% (+dental,gender) [author-selected]']
allr = pd.concat([e6, e5[e5.model.isin(keep5)]], ignore_index=True)
allr['model'] = allr['model'].replace({'LKB-cure physics-only': 'LKB-cure gEUD physics-only', 'LKB-cure grey-box (+dental,gender)': 'LKB-cure gEUD (+dental,gender)'})
allr.to_csv(f'{OUT}/E6_all_models.csv', index=False)
tab = allr[allr.failed == 0].groupby(['n_train', 'model']).agg(C=('C_index', 'mean'), C_sd=('C_index', 'std'), AUC=('AUC@60m', 'mean'), Brier=('Brier@60m', 'mean'), OE=('O/E', 'mean'), slope=('cal_slope', 'mean'), slope_sd=('cal_slope', 'std')).round(3)
print('=== E6 learning curve (hold-out) ===\n', tab.to_string())
tab.to_csv(f'{OUT}/E6_summary_table.csv')
print('\n=== selected v (% hottest volume) ===')
print(e6.groupby(['n_train', 'model'])['v_selected'].agg(['median', lambda s: s.quantile(0.1), lambda s: s.quantile(0.9)]).rename(columns={'<lambda_0>': 'p10', '<lambda_1>': 'p90'}).to_string())
piv = allr[allr.failed == 0].pivot_table(index=['n_train', 'rep'], columns='model', values='C_index')
pairs = [('LKB-cure D_v (+dental,gender)', 'Cox in-sample D_x% (+dental,gender)'), ('LKB-cure D_v (+dental,gender)', 'Cox D25% (+dental,gender) [author-selected]'), ('LKB-cure D_v (+dental,gender)', 'LKB-cure gEUD (+dental,gender)'), ('LKB-cure D_v physics-only', 'LKB-cure gEUD physics-only')]
print('\n=== paired dC on identical training subsets: mean [P(first better)] ===')
out = []
for a, b in pairs:
    d = (piv[a] - piv[b]).groupby(level=0)
    for n, g in d:
        out.append({'comparison': f'{a} - {b}', 'n_train': n, 'mean_dC': g.mean(), 'sd': g.std(), 'P_first_better': (g > 0).mean()})
pd_ = pd.DataFrame(out)
print(pd_.round(3).to_string(index=False))
pd_.to_csv(f'{OUT}/E6_paired.csv', index=False)
full = {}
for f in glob.glob(f'{OUT}/E6_part_*.pkl'):
    p = pickle.load(open(f, 'rb'))
    if p:
        full.update(p)
fp5, _ = pickle.load(open(f'{E5B}/E5_part_790.pkl', 'rb'))
for k in keep5:
    full[k.replace('LKB-cure physics-only', 'LKB-cure gEUD physics-only').replace('LKB-cure grey-box (+dental,gender)', 'LKB-cure gEUD (+dental,gender)')] = fp5[k]
brng = np.random.default_rng(7)
cal = []
for name, risk in full.items():
    oe, sl = calib(t_h, e_h, risk)
    bs = np.array([calib(t_h[i], e_h[i], risk[i]) for i in [brng.integers(0, len(t_h), len(t_h)) for _ in range(300)]])
    cal.append({'model': name, 'C': M.harrell_c(t_h, e_h, risk), 'O/E': oe, 'O/E_CI': f'{np.nanquantile(bs[:, 0], 0.025):.2f}-{np.nanquantile(bs[:, 0], 0.975):.2f}', 'slope': sl, 'slope_CI': f'{np.nanquantile(bs[:, 1], 0.025):.2f}-{np.nanquantile(bs[:, 1], 0.975):.2f}'})
cal = pd.DataFrame(cal)
print('\n=== n_train=790 hold-out calibration ===\n', cal.round(3).to_string(index=False))
cal.to_csv(f'{OUT}/E6_full_calibration.csv', index=False)
ref = 'LKB-cure D_v (+dental,gender)'
print('\n=== n_train=790 paired bootstrap dC vs', ref, '===')
for k in full:
    if k != ref:
        m, lo, hi = M.paired_bootstrap_delta(t_h, e_h, full[ref], full[k], B=1000)
        print(f'  minus {k}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sty = {'LKB-cure D_v physics-only': ('tab:purple', '--'), 'LKB-cure D_v (+dental,gender)': ('tab:purple', '-'), 'LKB-cure gEUD physics-only': ('tab:green', '--'), 'LKB-cure gEUD (+dental,gender)': ('tab:green', '-'), 'Cox in-sample D_x% (+dental,gender)': ('tab:blue', '-'), 'Cox D25% (+dental,gender) [author-selected]': ('tab:blue', ':')}
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
ok = allr[allr.failed == 0]
for name, g in ok.groupby('model'):
    c, ls = sty[name]
    for j, met in enumerate(['C_index', 'cal_slope']):
        mm = g.groupby('n_train')[met].agg(['mean', 'std'])
        ax[j].errorbar(mm.index * (1 + 0.025 * list(sty).index(name)), mm['mean'], yerr=mm['std'], color=c, ls=ls, marker='o', ms=4, capsize=2, label=name)
ax[0].set(xscale='log', xlabel='training patients', ylabel='C-index (hold-out)', title='A. Discrimination')
ax[1].axhline(1, color='k', lw=0.8)
ax[1].set(xscale='log', xlabel='training patients', ylabel='calibration slope', title='B. Calibration slope')
ax[0].legend(fontsize=7)
for name, g in e6.groupby('model'):
    c, ls = sty[name]
    vv = g.groupby('n_train')['v_selected'].agg(['median', lambda s: s.quantile(0.1), lambda s: s.quantile(0.9)])
    vv.columns = ['med', 'p10', 'p90']
    ax[2].errorbar(vv.index, vv['med'], yerr=[vv['med'] - vv['p10'], vv['p90'] - vv['med']], color=c, ls=ls, marker='o', capsize=3, label=name)
ax[2].set(xscale='log', xlabel='training patients', ylabel='selected v (% hottest volume)', title='C. Learned critical volume v (median, 10-90%)')
ax[2].legend(fontsize=7)
plt.tight_layout()
plt.savefig(f'{OUT}/fig_E6_partial_volume.png', dpi=150)
print(f'\n[done] {time.time() - t0:.0f}s')
