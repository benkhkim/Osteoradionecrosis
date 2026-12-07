import os
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
CSV = 'TTE_ORN_data_Figshare.csv'
DJ = 'results/R1_revision/disjoint_folds'
OUT = 'results/R2_revision'
os.makedirs(OUT, exist_ok=True)
K, N_SUB = (5, 78)
df = pd.read_csv(CSV)

def pair_mats(t, e, risk):
    comp = (t[:, None] < t[None, :]) & (e[:, None] == 1)
    tie_t = (t[:, None] == t[None, :]) & (e[:, None] == 1) & (e[None, :] == 0)
    comp = comp | tie_t
    conc = np.where(risk[:, None] > risk[None, :], 1.0, np.where(risk[:, None] == risk[None, :], 0.5, 0.0))
    return (comp.astype(float), conc * comp)
folds = []
for k in range(K):
    p = pd.read_csv(f'{DJ}/pred_fold_{k}.csv', index_col=0)
    te = df.loc[p.index]
    t, e = (te['Time to event'].values.astype(float), te['ORN status'].values.astype(int))
    folds.append((p, t, e))
p0, t0, e0 = folds[0]
c_lib = concordance_index(t0, -p0['A|50|0'].values, e0)
cp, cc = pair_mats(t0, e0, p0['A|50|0'].values)
assert abs(c_lib - cc.sum() / cp.sum()) < 1e-09, (c_lib, cc.sum() / cp.sum())

def prepare(a, b, n):
    out = []
    for p, t, e in folds:
        reps = [r for r in range(10) if f'{a}|{n}|{r}' in p and f'{b}|{n}|{r}' in p]
        comp = None
        ca, cb = ([], [])
        for r in reps:
            cpa, cca = pair_mats(t, e, p[f'{a}|{n}|{r}'].values)
            _, ccb = pair_mats(t, e, p[f'{b}|{n}|{r}'].values)
            comp = cpa
            ca.append(cca)
            cb.append(ccb)
        out.append({'comp': comp, 'ca': np.array(ca), 'cb': np.array(cb), 'alive': np.ones(len(t), bool)})
    return out

def fold_stats(f):
    m = f['alive']
    sub = np.ix_(m, m)
    comp = f['comp'][sub]
    sym = comp + comp.T
    ca = np.array([x[sub] for x in f['ca']])
    cb = np.array([x[sub] for x in f['cb']])
    Cp = comp.sum()
    Ca, Cb = (ca.sum(axis=(1, 2)), cb.sum(axis=(1, 2)))
    cp_i = sym.sum(axis=1)
    ca_i = ca.sum(axis=2) + ca.sum(axis=1)
    cb_i = cb.sum(axis=2) + cb.sum(axis=1)
    mean_now = np.mean(Ca / Cp - Cb / Cp)
    loo = np.mean((Ca[:, None] - ca_i) / (Cp - cp_i) - (Cb[:, None] - cb_i) / (Cp - cp_i), axis=0)
    return (mean_now, loo, np.where(m)[0])

def worst_case(a, b, n, max_remove=600):
    fs = prepare(a, b, n)
    stats_ = [fold_stats(f) for f in fs]
    path = [np.mean([s[0] for s in stats_])]
    removed, ids = (0, [])
    while removed < max_remove and path[-1] > 0:
        best = None
        for k, (now, loo, idx) in enumerate(stats_):
            dec = (loo - now) / K
            j = int(np.argmin(dec))
            if best is None or dec[j] < best[0]:
                best = (dec[j], k, idx[j])
        _, k, i = best
        fs[k]['alive'][i] = False
        ids.append(folds[k][0].index[i])
        stats_[k] = fold_stats(fs[k])
        removed += 1
        path.append(np.mean([s[0] for s in stats_]))
    return (np.array(path), ids)

def random_case(a, b, n, reps=2000, seed=7):
    fs = prepare(a, b, n)
    sizes = [len(f['alive']) for f in fs]
    offs = np.cumsum([0] + sizes)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        drop = rng.choice(offs[-1], N_SUB, replace=False)
        ms = []
        for k, f in enumerate(fs):
            f['alive'][:] = True
            loc = drop[(drop >= offs[k]) & (drop < offs[k + 1])] - offs[k]
            f['alive'][loc] = False
            ms.append(fold_stats(f)[0])
        vals.append(np.mean(ms))
    return np.array(vals)

def constrained_worst(a, b, n, max_ev=13, max_nev=65):
    fs = prepare(a, b, n)
    ev = [folds[k][2] for k in range(K)]
    stats_ = [fold_stats(f) for f in fs]
    path, cnt = ([np.mean([s[0] for s in stats_])], {1: 0, 0: 0})
    cap = {1: max_ev, 0: max_nev}
    while cnt[1] + cnt[0] < max_ev + max_nev:
        best = None
        for k, (now, loo, idx) in enumerate(stats_):
            dec = (loo - now) / K
            for j in np.argsort(dec):
                cls = int(ev[k][idx[j]])
                if cnt[cls] < cap[cls]:
                    if best is None or dec[j] < best[0]:
                        best = (dec[j], k, idx[j], cls)
                    break
        if best is None or best[0] >= 0:
            break
        _, k, i, cls = best
        fs[k]['alive'][i] = False
        cnt[cls] += 1
        stats_[k] = fold_stats(fs[k])
        path.append(np.mean([s[0] for s in stats_]))
    return (path[-1], cnt)
rows, drivers = ([], [])
for a, b in [('A', 'C'), ('B', 'C')]:
    for n in (50, 100):
        path, ids = worst_case(a, b, n)
        sub = df.loc[ids]
        drivers.append({'comparison': f'{a} - {b}', 'n_train': n, 'removed': len(ids), 'ORN events among removed': int(sub['ORN status'].sum()), 'median D30% removed (Gy)': round(sub['D30%'].median(), 1), 'median D30% cohort (Gy)': round(df['D30%'].median(), 1), 'median time removed (mo)': round(sub['Time to event'].median(), 1)})
        rnd = random_case(a, b, n)
        cw, cnt = constrained_worst(a, b, n)
        n_flip = int(np.argmax(path <= 0)) if (path <= 0).any() else None
        rows.append({'comparison': f'{a} - {b}', 'n_train': n, 'dC all patients': round(path[0], 4), 'removals needed for dC <= 0': n_flip, 'constrained worst case (<=13 ORN, <=65 non-ORN): dC': round(cw, 4), 'constrained: removed ORN / non-ORN': f'{cnt[1]} / {cnt[0]}', 'as % of cohort': None if n_flip is None else round(100 * n_flip / len(df), 1), 'random removal of 78: median dC': round(np.median(rnd), 4), 'random removal of 78: 2.5-97.5%': f'{np.quantile(rnd, 0.025):.4f} to {np.quantile(rnd, 0.975):.4f}', 'random removal of 78: share dC <= 0': round(float((rnd <= 0).mean()), 4)})
        pd.Series(path).to_csv(f'{OUT}/tipping_path_{a}{b}_{n}.csv', index=False)
res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/R2_tipping_point.csv', index=False)
pd.DataFrame(drivers).to_csv(f'{OUT}/R2_tipping_point_drivers.csv', index=False)
print(pd.DataFrame(drivers).to_string(index=False))
with pd.option_context('display.width', 250, 'display.max_columns', 20):
    print(res.T.to_string(header=False))
