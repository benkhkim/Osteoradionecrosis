import argparse
import json
import os
import re
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')
CONFIG = {'time_col': ['Time to event'], 'event_col': ['ORN status'], 'clinical': {'dental_extraction': ['Pre-RT dental extractions', 'Pre-RT Dental Extractions'], 'gender': ['Gender'], 'age': ['Age'], 'smoking': ['Smoking status', 'Smoking Status'], 'chemo': ['Chemotherapy'], 'postop': ['Postop RT vs. Definitive RT', 'Post-Operative RT vs. Definitive RT'], 'site': ['Tumor site group', 'Tumor Site Group'], 'mandible_volume': ['Mandible volume (cc)', 'Mandible Volume']}, 'prior': {'TD50': (np.log(60.0), 0.3), 'm': (np.log(0.2), 0.5), 'n': (np.log(0.1), 1.0)}, 'beta_sd': 0.5, 'kappa_grid': [0.1, 0.25, 0.5, 1, 2, 4, 1000.0]}

def pick(df, cands):
    for c in cands:
        if c in df.columns:
            return c
    low = {c.lower().strip(): c for c in df.columns}
    for c in cands:
        if c.lower().strip() in low:
            return low[c.lower().strip()]
    return None

def dose_quantile_columns(df):
    out = []
    for c in df.columns:
        m = re.match('^\\s*D\\s*([0-9]+(?:\\.[0-9]+)?)\\s*%\\s*$', str(c))
        if m:
            out.append((float(m.group(1)), c))
    out.sort()
    return ([p for p, _ in out], [c for _, c in out])

def v_columns(df):
    out = []
    for c in df.columns:
        m = re.match('^\\s*V\\s*([0-9]+)\\s*(Gy)?\\s*$', str(c))
        if m:
            out.append((int(m.group(1)), c))
    out.sort()
    return [c for _, c in out]

def dvh_bins_from_quantiles(D, pcts):
    p = np.concatenate([[0.0], np.asarray(pcts), [100.0]]) / 100.0
    Dext = np.column_stack([D[:, :1], D, D[:, -1:]])
    w = np.diff(p)
    d_mid = 0.5 * (Dext[:, :-1] + Dext[:, 1:])
    return (np.clip(d_mid, 0.01, None), w)

def geud(d_mid, w, n):
    a = 1.0 / n
    return np.exp(n * logsumexp(np.log(w)[None, :] + a * np.log(d_mid), axis=1))

def load(csv, cfg):
    df = pd.read_csv(csv)
    tcol, ecol = (pick(df, cfg['time_col']), pick(df, cfg['event_col']))
    assert tcol and ecol, f'time/event columns not found. Columns: {list(df.columns)[:40]}'
    pcts, dcols = dose_quantile_columns(df)
    assert len(dcols) >= 5, 'D_x% columns not found; check naming.'
    vcols = v_columns(df)
    clin = {k: pick(df, v) for k, v in cfg['clinical'].items()}
    print('[columns] time:', tcol, '| event:', ecol, '| D-cols:', len(dcols), '| V-cols:', len(vcols))
    print('[columns] clinical map:', clin)
    keep = [tcol, ecol] + dcols + vcols + [c for c in clin.values() if c]
    df = df[keep].dropna(subset=[tcol, ecol] + dcols).copy()
    df = df[df[tcol] > 0]
    df[ecol] = df[ecol].astype(int)
    return (df, tcol, ecol, pcts, dcols, vcols, {k: v for k, v in clin.items() if v})

def clinical_design(train, test, clin):
    parts_tr, parts_te = ([], [])
    for key, col in clin.items():
        s_tr, s_te = (train[col], test[col])
        if pd.api.types.is_numeric_dtype(s_tr) and s_tr.nunique() > 2:
            mu, sd = (s_tr.mean(), s_tr.std() + 1e-09)
            parts_tr.append(((s_tr.fillna(mu) - mu) / sd).rename(key))
            parts_te.append(((s_te.fillna(mu) - mu) / sd).rename(key))
        else:
            vc = s_tr.astype(str).value_counts()
            rare = set(vc[vc < 20].index)
            s_tr = s_tr.astype(str).where(~s_tr.astype(str).isin(rare), 'Other')
            s_te = s_te.astype(str).where(~s_te.astype(str).isin(rare | set(s_te.astype(str)) - set(vc.index)), 'Other')
            cats = sorted(s_tr.astype(str).unique())
            for c in cats[1:]:
                parts_tr.append((s_tr.astype(str) == c).astype(float).rename(f'{key}={c}'))
                parts_te.append((s_te.astype(str) == c).astype(float).rename(f'{key}={c}'))
    Ztr = pd.concat(parts_tr, axis=1) if parts_tr else pd.DataFrame(index=train.index)
    Zte = pd.concat(parts_te, axis=1).reindex(columns=Ztr.columns, fill_value=0.0) if parts_te else pd.DataFrame(index=test.index)
    return (Ztr, Zte)

class LKBCure:

    def __init__(self, prior, beta_sd=0.5, kappa=1.0, use_clinical=True):
        self.prior, self.beta_sd, self.kappa, self.use_clinical = (prior, beta_sd, kappa, use_clinical)

    def _unpack(self, th):
        lTD50, lm, ln, ls, lk = th[:5]
        beta = th[5:] if self.use_clinical else np.zeros(0)
        return (np.exp(lTD50), np.exp(lm), np.exp(ln), np.exp(ls), np.exp(lk), beta)

    def _p_inf(self, th, d_mid, w, Z):
        TD50, m, n, _, _, beta = self._unpack(th)
        g = geud(d_mid, w, n)
        eta = (g - TD50) / (m * TD50)
        if self.use_clinical and Z.shape[1]:
            eta = eta + Z @ beta
        return (np.clip(norm.cdf(eta), 1e-08, 1 - 1e-08), g)

    def _nlp(self, th, d_mid, w, Z, t, e):
        p, _ = self._p_inf(th, d_mid, w, Z)
        _, _, _, s, k, beta = self._unpack(th)
        z = (t / s) ** k
        F = 1 - np.exp(-z)
        logf = np.log(k / s) + (k - 1) * np.log(t / s) - z
        ll = np.where(e == 1, np.log(p) + logf, np.log(np.clip(1 - p * F, 1e-12, None)))
        pr = 0.0
        for i, key in enumerate(['TD50', 'm', 'n']):
            mu, sd = self.prior[key]
            pr += 0.5 * ((th[i] - mu) / (sd * self.kappa)) ** 2
        pr += 0.5 * np.sum((beta / self.beta_sd) ** 2)
        return -ll.sum() + pr

    def fit(self, d_mid, w, Z, t, e):
        p0 = [self.prior['TD50'][0], self.prior['m'][0], self.prior['n'][0], np.log(np.median(t[e == 1]) if e.sum() else 24.0), 0.0]
        th0 = np.array(p0 + ([0.0] * Z.shape[1] if self.use_clinical else []))
        bounds = [(np.log(20), np.log(150)), (np.log(0.02), np.log(2.0)), (np.log(0.01), np.log(3.0)), (np.log(1), np.log(600)), (np.log(0.2), np.log(5))] + [(-5, 5)] * (len(th0) - 5)
        res = minimize(self._nlp, th0, args=(d_mid, w, Z, t, e), method='L-BFGS-B', bounds=bounds, options={'maxiter': 3000})
        self.theta_, self.success_ = (res.x, res.success)
        TD50, m, n, s, k, beta = self._unpack(res.x)
        self.params_ = {'TD50': TD50, 'm': m, 'n': n, 'weibull_scale': s, 'weibull_shape': k}
        self.beta_ = beta
        return self

    def risk(self, d_mid, w, Z, t_h):
        p, _ = self._p_inf(self.theta_, d_mid, w, Z)
        s, k = (self.params_['weibull_scale'], self.params_['weibull_shape'])
        return p * (1 - np.exp(-(t_h / s) ** k))

    def ntcp_inf(self, d_mid, w, Z):
        return self._p_inf(self.theta_, d_mid, w, Z)[0]

def km(t, e):
    order = np.argsort(t)
    t, e = (t[order], e[order])
    uniq = np.unique(t[e == 1])
    S, s = ([], 1.0)
    for u in uniq:
        at_risk = (t >= u).sum()
        d = ((t == u) & (e == 1)).sum()
        s *= 1 - d / at_risk
        S.append(s)
    uniq, S = (np.asarray(uniq), np.asarray(S))
    return lambda x: np.array([S[uniq <= xi][-1] if (uniq <= xi).any() else 1.0 for xi in np.atleast_1d(x)])

def harrell_c(t, e, risk):
    from lifelines.utils import concordance_index
    return concordance_index(t, -risk, e)

def ipcw_auc_brier(t_tr, e_tr, t, e, risk, th):
    G = km(t_tr, 1 - e_tr)
    Gt = max(G(th)[0], 1e-06)
    case = (t <= th) & (e == 1)
    ctrl = t > th
    Gi = np.clip(G(t - 1e-09), 1e-06, None)
    wc = np.where(case, 1 / Gi, 0.0)
    rc, rn = (risk[case], risk[ctrl])
    if case.sum() and ctrl.sum():
        comp = (rc[:, None] > rn[None, :]) + 0.5 * (rc[:, None] == rn[None, :])
        auc = float((wc[case][:, None] * comp).sum() / (wc[case].sum() * ctrl.sum()))
    else:
        auc = np.nan
    bs = np.mean(np.where(case, (1 - risk) ** 2 / Gi, 0) + np.where(ctrl, risk ** 2 / Gt, 0))
    return (auc, float(bs))

def calibration_table(t, e, risk, th, bins=5):
    q = pd.qcut(risk, bins, labels=False, duplicates='drop')
    rows = []
    for b in np.unique(q):
        idx = q == b
        obs = 1 - km(t[idx], e[idx])(th)[0]
        rows.append({'bin': int(b), 'pred': float(risk[idx].mean()), 'obs_KM': float(obs), 'n': int(idx.sum())})
    df = pd.DataFrame(rows)
    return df

def evaluate(name, t_tr, e_tr, t, e, risk, th):
    auc, bs = ipcw_auc_brier(t_tr, e_tr, t, e, risk, th)
    return {'model': name, 'C_index': harrell_c(t, e, risk), f'AUC@{th:g}m': auc, f'Brier@{th:g}m': bs}

def fit_cox(Xtr, ttr, etr, Xte, th, penalizer=0.1):
    from lifelines import CoxPHFitter
    d = Xtr.copy()
    d['T'], d['E'] = (ttr, etr)
    cph = CoxPHFitter(penalizer=penalizer, l1_ratio=0.0).fit(d, 'T', 'E')
    S = cph.predict_survival_function(Xte, times=[th]).values.ravel()
    return (cph, 1 - S)

def fit_waft_reference(tr, te, tcol, ecol, clin, th):
    from lifelines import WeibullAFTFitter
    need = [clin.get('dental_extraction'), 'D25%', clin.get('gender')]
    if any((c is None or c not in tr.columns for c in need)):
        return None

    def prep(d):
        x = pd.DataFrame({'dental': d[need[0]].astype(float), 'D25': d['D25%'].astype(float), 'male': d[need[2]].astype(str).str.lower().str.startswith('m').astype(float)})
        return x
    xtr = prep(tr)
    xtr['T'], xtr['E'] = (tr[tcol].values, tr[ecol].values)
    aft = WeibullAFTFitter().fit(xtr, 'T', 'E')
    S = aft.predict_survival_function(prep(te), times=[th]).values.ravel()
    return 1 - S

def monotonic_violation(predict_fn, D, scale=1.05):
    r0, r1 = (predict_fn(D), predict_fn(D * scale))
    return float(np.mean(r1 < r0 - 1e-09))

def fit_predict_all(tr, te, tcol, ecol, pcts, dcols, clin, th, include_waft=True):
    ttr, etr = (tr[tcol].values.astype(float), tr[ecol].values)
    dm_tr, w = dvh_bins_from_quantiles(tr[dcols].values.astype(float), pcts)
    dm_te, _ = dvh_bins_from_quantiles(te[dcols].values.astype(float), pcts)
    Ztr, Zte = clinical_design(tr, te, clin)
    out = {}
    phys = LKBCure(CONFIG['prior'], use_clinical=False).fit(dm_tr, w, Ztr.values[:, :0], ttr, etr)
    out['LKB-cure (physics only)'] = phys.risk(dm_te, w, Zte.values[:, :0], th)
    grey = LKBCure(CONFIG['prior'], CONFIG['beta_sd']).fit(dm_tr, w, Ztr.values, ttr, etr)
    out['Grey-box LKB + clinical (PIML)'] = grey.risk(dm_te, w, Zte.values, th)
    mu, sd = (tr[dcols].mean(), tr[dcols].std() + 1e-09)
    Xtr = pd.concat([((tr[dcols] - mu) / sd).reset_index(drop=True), Ztr.reset_index(drop=True)], axis=1)
    Xte = pd.concat([((te[dcols] - mu) / sd).reset_index(drop=True), Zte.reset_index(drop=True)], axis=1)
    try:
        _, out['Cox PH (all D_x% + clinical)'] = fit_cox(Xtr, ttr, etr, Xte, th)
    except Exception as ex:
        out['Cox PH (all D_x% + clinical)'] = np.full(len(te), np.nan)
    if include_waft:
        try:
            r = fit_waft_reference(tr, te, tcol, ecol, clin, th)
            if r is not None:
                out['Weibull AFT reference (dental+D25+gender)'] = r
        except Exception:
            pass
    return out

def repeated_cv(df, tcol, ecol, pcts, dcols, clin, th, folds=5, repeats=3, seed=0):
    from sklearn.model_selection import RepeatedStratifiedKFold
    rows = []
    rskf = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    for k, (i_tr, i_te) in enumerate(rskf.split(df, df[ecol])):
        tr, te = (df.iloc[i_tr], df.iloc[i_te])
        preds = fit_predict_all(tr, te, tcol, ecol, pcts, dcols, clin, th)
        for name, rk in preds.items():
            if np.isnan(rk).any():
                continue
            ev = evaluate(name, tr[tcol].values.astype(float), tr[ecol].values, te[tcol].values.astype(float), te[ecol].values, rk, th)
            ev['fold'] = k
            rows.append(ev)
    return pd.DataFrame(rows)

def learning_curve(df, tcol, ecol, pcts, dcols, clin, th, sizes=(100, 200, 400, 790), reps=10, seed=0):
    rng = np.random.default_rng(seed)
    dev, hold = train_test_split(df, test_size=0.3, stratify=df[ecol], random_state=seed)
    rows = []
    for nsz in sizes:
        for r in range(reps if nsz < len(dev) else 1):
            sub = dev.sample(n=min(nsz, len(dev)), random_state=int(rng.integers(1000000000.0)))
            if sub[ecol].sum() < 5:
                continue
            preds = fit_predict_all(sub, hold, tcol, ecol, pcts, dcols, clin, th, include_waft=False)
            for name, rk in preds.items():
                if np.isnan(rk).any():
                    continue
                ev = evaluate(name, sub[tcol].values.astype(float), sub[ecol].values, hold[tcol].values.astype(float), hold[ecol].values, rk, th)
                ev.update({'n_train': nsz, 'rep': r, 'events_train': int(sub[ecol].sum())})
                rows.append(ev)
    return pd.DataFrame(rows)

def paired_bootstrap_delta(t, e, ra, rb, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(B):
        i = rng.integers(0, len(t), len(t))
        if e[i].sum() < 2:
            continue
        d.append(harrell_c(t[i], e[i], ra[i]) - harrell_c(t[i], e[i], rb[i]))
    d = np.array(d)
    return (float(np.mean(d)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)))

def main(a):
    os.makedirs(a.out, exist_ok=True)
    df, tcol, ecol, pcts, dcols, vcols, clin = load(a.csv, CONFIG)
    print(f'[data] N={len(df)}, events={df[ecol].sum()} ({df[ecol].mean():.1%}), median FU={df[tcol].median():.1f} m')
    tr, te = train_test_split(df, test_size=a.test_size, stratify=df[ecol], random_state=a.seed)
    ttr, etr = (tr[tcol].values.astype(float), tr[ecol].values)
    tte, ete = (te[tcol].values.astype(float), te[ecol].values)
    Dtr, Dte = (tr[dcols].values.astype(float), te[dcols].values.astype(float))
    dm_tr, w = dvh_bins_from_quantiles(Dtr, pcts)
    dm_te, _ = dvh_bins_from_quantiles(Dte, pcts)
    Ztr, Zte = clinical_design(tr, te, clin)
    th = a.horizon
    results, preds = ([], {})
    phys = LKBCure(CONFIG['prior'], kappa=1.0, use_clinical=False).fit(dm_tr, w, Ztr.values[:, :0], ttr, etr)
    preds['LKB-cure (physics only)'] = phys.risk(dm_te, w, Zte.values[:, :0], th)
    grey = LKBCure(CONFIG['prior'], CONFIG['beta_sd'], kappa=1.0).fit(dm_tr, w, Ztr.values, ttr, etr)
    preds['Grey-box LKB + clinical (PIML)'] = grey.risk(dm_te, w, Zte.values, th)
    feat = dcols
    mu, sd = (tr[feat].mean(), tr[feat].std() + 1e-09)
    Xtr = pd.concat([((tr[feat] - mu) / sd).reset_index(drop=True), Ztr.reset_index(drop=True)], axis=1)
    Xte = pd.concat([((te[feat] - mu) / sd).reset_index(drop=True), Zte.reset_index(drop=True)], axis=1)
    cox, preds['Cox PH (all D_x% + clinical)'] = fit_cox(Xtr, ttr, etr, Xte, th)
    r = fit_waft_reference(tr, te, tcol, ecol, clin, th)
    if r is not None:
        preds['Weibull AFT reference (dental+D25+gender)'] = r
    for name, rk in preds.items():
        results.append(evaluate(name, ttr, etr, tte, ete, rk, th))
    res = pd.DataFrame(results)
    print('\n=== Test-set performance ===\n', res.round(3).to_string(index=False))

    def f_grey(D):
        dm, _ = dvh_bins_from_quantiles(D, pcts)
        return grey.risk(dm, w, Zte.values, th)

    def f_cox(D):
        Xd = Xte.copy()
        Xd[dcols] = (D - mu[dcols].values) / sd[dcols].values
        return 1 - cox.predict_survival_function(Xd, times=[th]).values.ravel()
    mono = {'Grey-box': monotonic_violation(f_grey, Dte), 'Cox PH': monotonic_violation(f_cox, Dte)}
    print('\n=== Dose-monotonicity violation rate (risk decreases when dose x1.05) ===\n', mono)
    sweep = []
    for k in CONFIG['kappa_grid']:
        mdl = LKBCure(CONFIG['prior'], CONFIG['beta_sd'], kappa=k).fit(dm_tr, w, Ztr.values, ttr, etr)
        rk = mdl.risk(dm_te, w, Zte.values, th)
        ev = evaluate(f'kappa={k}', ttr, etr, tte, ete, rk, th)
        ev.update({'kappa': k, **{f'fit_{p}': v for p, v in mdl.params_.items() if p in ('TD50', 'm', 'n')}})
        sweep.append(ev)
    sweep = pd.DataFrame(sweep)
    print('\n=== Prior-strength sweep (grey-box) ===\n', sweep.round(3).to_string(index=False))
    rng = np.random.default_rng(a.seed)
    boots = []
    for b in range(a.boot):
        idx = rng.integers(0, len(ttr), len(ttr))
        mb = LKBCure(CONFIG['prior'], CONFIG['beta_sd']).fit(dm_tr[idx], w, Ztr.values[idx], ttr[idx], etr[idx])
        boots.append(mb.params_)
    boots = pd.DataFrame(boots)
    ci = {p: [float(grey.params_[p]), float(boots[p].quantile(0.025)), float(boots[p].quantile(0.975))] for p in ('TD50', 'm', 'n')} if a.boot else {}
    print('\n=== Grey-box physics parameters [MAP, 2.5%, 97.5%] ===\n', json.dumps(ci, indent=1))
    cal = {name: calibration_table(tte, ete, rk, th) for name, rk in preds.items()}
    make_figures(a.out, cal, grey, phys, Ztr, w, sweep, boots, th)
    res.to_csv(os.path.join(a.out, 'test_performance.csv'), index=False)
    sweep.to_csv(os.path.join(a.out, 'prior_strength_sweep.csv'), index=False)
    boots.to_csv(os.path.join(a.out, 'bootstrap_params.csv'), index=False)
    pd.Series(dict(zip(Ztr.columns, grey.beta_))).to_csv(os.path.join(a.out, 'greybox_clinical_coefs.csv'))
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump({'N': int(len(df)), 'events': int(df[ecol].sum()), 'horizon_m': th, 'greybox_params_CI': ci, 'monotonicity_violation': mono, 'prior': {k: list(v) for k, v in CONFIG['prior'].items()}}, f, indent=1)
    names = list(preds)
    g = 'Grey-box LKB + clinical (PIML)'
    deltas = {f'{g} minus {o}': paired_bootstrap_delta(tte, ete, preds[g], preds[o]) for o in names if o != g}
    print('\n=== Paired bootstrap Delta C-index (mean, 95% CI) ===')
    for k, v in deltas.items():
        print(f'  {k}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]')
    json.dump(deltas, open(os.path.join(a.out, 'delta_cindex.json'), 'w'), indent=1)
    if a.cv_repeats:
        cv = repeated_cv(df, tcol, ecol, pcts, dcols, clin, th, repeats=a.cv_repeats, seed=a.seed)
        cv.to_csv(os.path.join(a.out, 'repeated_cv.csv'), index=False)
        print('\n=== Repeated 5-fold CV (mean +/- SD) ===')
        print(cv.drop(columns='fold').groupby('model').agg(['mean', 'std']).round(3).to_string())
    if a.lc_reps:
        lc = learning_curve(df, tcol, ecol, pcts, dcols, clin, th, reps=a.lc_reps, seed=a.seed)
        lc.to_csv(os.path.join(a.out, 'learning_curve.csv'), index=False)
        print('\n=== Learning curve (C-index mean +/- SD on fixed 30% hold-out) ===')
        print(lc.groupby(['n_train', 'model'])['C_index'].agg(['mean', 'std', 'count']).round(3).to_string())
        plot_lc(a.out, lc, th)
    print(f'\n[saved] {a.out}/')

def plot_lc(out, lc, th):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    auc = [c for c in lc.columns if c.startswith('AUC@')][0]
    for i, met in enumerate(['C_index', auc]):
        for name, gdf in lc.groupby('model'):
            m = gdf.groupby('n_train')[met].agg(['mean', 'std'])
            ax[i].errorbar(m.index, m['mean'], yerr=m['std'], marker='o', capsize=3, label=name)
        ax[i].set(xscale='log', xlabel='training patients', ylabel=met, title=f'Learning curve: {met}')
    ax[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out, 'fig_learning_curve.png'), dpi=150)

def make_figures(out, cal, grey, phys, Ztr, w, sweep, boots, th):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
    for name, c in cal.items():
        ax[0].plot(c['pred'], c['obs_KM'], 'o-', label=name)
    mx = max((max(c['pred'].max(), c['obs_KM'].max()) for c in cal.values())) * 1.1
    ax[0].plot([0, mx], [0, mx], 'k--', lw=1)
    ax[0].set(xlabel=f'Predicted risk at {th:g} m', ylabel='Observed (1-KM)', title='A. Calibration (quintiles)')
    ax[0].legend(fontsize=7)
    g = np.linspace(10, 80, 200)
    for mdl, lab in [(phys, 'physics only'), (grey, 'grey-box')]:
        P = mdl.params_
        ax[1].plot(g, norm.cdf((g - P['TD50']) / (P['m'] * P['TD50'])), label=f'{lab} (n={P['n']:.2f})')
    ax[1].set(xlabel='mandible gEUD (Gy)', ylabel='NTCP$_\\infty$', title='B. Learned dose-response')
    ax[1].legend()
    kx = np.arange(len(sweep))
    ax[2].plot(kx, sweep['C_index'], 'o-', label='C-index')
    ax[2].plot(kx, sweep[[c for c in sweep.columns if c.startswith('AUC@')][0]], 's-', label=f'AUC@{th:g}m')
    ax[2].set_xticks(kx)
    ax[2].set_xticklabels([f'{k:g}' for k in sweep['kappa']])
    ax[2].set(xlabel='prior SD multiplier kappa (small = rigid physics)', title='C. Prior-strength sweep')
    ax[2].legend()
    if len(boots):
        ax[3].hist(boots['n'], bins=25, color='gray')
        ax[3].axvline(grey.params_['n'], color='r')
    ax[3].set(xlabel='volume parameter n', title='D. Bootstrap distribution of n')
    plt.tight_layout()
    plt.savefig(os.path.join(out, 'fig_orn_piml.png'), dpi=150)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', default='results')
    ap.add_argument('--horizon', type=float, default=60.0)
    ap.add_argument('--test_size', type=float, default=0.3)
    ap.add_argument('--boot', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--cv_repeats', type=int, default=3)
    ap.add_argument('--lc_reps', type=int, default=10)
    main(ap.parse_args())
