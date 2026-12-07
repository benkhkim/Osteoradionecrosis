import argparse
import numpy as np
import pandas as pd
D_PCTS = [0.5, 1, 2, 3] + list(range(5, 100, 5)) + [97, 98, 99, 99.5]
V_DOSES = list(range(5, 85, 5))

def simulate(n=1129, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        frac_hi = rng.beta(2, 5)
        d_hi = rng.normal(64, 6)
        d_lo = rng.normal(28, 9)
        nvox = 4000
        k = int(frac_hi * nvox)
        dose = np.concatenate([rng.normal(d_hi, 4, k), np.abs(rng.normal(d_lo, 10, nvox - k))])
        dose = np.clip(dose, 0.1, 78)
        vol = rng.normal(70, 12)
        rec = {'Gender': rng.choice(['Male', 'Female'], p=[0.83, 0.17]), 'Age': float(np.round(rng.normal(60, 9))), 'Smoking Status': rng.choice(['Current', 'Former', 'Never'], p=[0.14, 0.48, 0.38]), 'Smoking Pack-Years': float(max(0, rng.normal(15, 15))), 'Pre-RT dental extractions': int(rng.random() < 0.27), 'Chemotherapy': rng.choice(['Concurrent', 'Induction and concurrent', 'No chemotherapy', 'Induction'], p=[0.5, 0.23, 0.19, 0.08]), 'Post-Operative RT vs. Definitive RT': rng.choice(['Postoperative', 'Definitive'], p=[0.17, 0.83]), 'Tumor Site Group': rng.choice(['Oropharynx', 'Oral cavity', 'Larynx/hypopharynx', 'Other'], p=[0.65, 0.18, 0.15, 0.02]), 'Mandible Volume': vol}
        for p in D_PCTS:
            rec[f'D{p:g}%'] = float(np.percentile(dose, 100 - p))
        for v in V_DOSES:
            rec[f'V{v}'] = float((dose >= v).mean() * vol)
        v60 = (dose >= 60).mean()
        lin = -3.2 + 5.0 * v60 + 0.9 * rec['Pre-RT dental extractions'] * (1 + 2 * v60) + 0.3 * (rec['Gender'] == 'Male') + 0.4 * (rec['Tumor Site Group'] == 'Oral cavity')
        p_inf = 1 / (1 + np.exp(-lin))
        will_event = rng.random() < p_inf
        t_event = 30 * rng.weibull(1.1) if will_event else np.inf
        t_cens = rng.uniform(6, 180)
        rec['Time to event'] = float(min(t_event, t_cens))
        rec['ORN status'] = int(t_event <= t_cens)
        rec['Overall Survival'] = int(rng.random() < 0.7)
        rows.append(rec)
    return pd.DataFrame(rows)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1129)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='mock_orn.csv')
    a = ap.parse_args()
    df = simulate(a.n, a.seed)
    df.to_csv(a.out, index=False)
    print(f'wrote {a.out}: n={len(df)}, events={df['ORN status'].sum()} ({df['ORN status'].mean():.1%})')
