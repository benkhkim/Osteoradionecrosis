import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orn_structured_models as M
CSV = os.environ.get('CSV', 'TTE_ORN_data_Figshare.csv')
df, tcol, ecol, pcts, dcols, vcols, clin = M.load(CSV, M.CONFIG)
SPARSE = {k: clin[k] for k in ('dental_extraction', 'gender')}
W1 = np.array([1.0])
FLAT = M.CONFIG['prior']

def fit_dv(data):
    Z, _ = M.clinical_design(data, data, SPARSE)
    t, e = (data[tcol].values.astype(float), data[ecol].values)
    best = (np.inf, None)
    for v, c in zip(pcts, dcols):
        d = np.clip(data[c].values.astype(float), 0.01, None)[:, None]
        m = M.LKBCure(FLAT, M.CONFIG['beta_sd'], kappa=1000.0).fit(d, W1, Z.values, t, e)
        nlp = m._nlp(m.theta_, d, W1, Z.values, t, e) + 0.5 * np.log(v / 100 / (1 - v / 100)) ** 2
        if nlp < best[0]:
            best = (nlp, v)
    return best[1]
print('point estimate v =', fit_dv(df))
rng = np.random.default_rng(11)
vb = [fit_dv(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(int(os.environ.get('NBOOT', 60)))]
vals, cnt = np.unique(vb, return_counts=True)
print('bootstrap v: median %.1f, 2.5-97.5%%: %.1f-%.1f' % (np.median(vb), *np.percentile(vb, [2.5, 97.5])), dict(zip(vals, cnt)))
