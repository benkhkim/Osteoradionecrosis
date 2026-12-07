import numpy as np, pandas as pd
raw = pd.read_csv('TTE_ORN_data_Figshare.csv')
vd = np.arange(5, 85, 5)
vc = [f'V{x}Gy' for x in vd]
err = []
for i in range(len(raw)):
    V = raw.loc[i, vc].values.astype(float)
    for p in (10, 25, 50, 75):
        D = raw.loc[i, f'D{p}%']
        if 5 <= D <= 80:
            err.append(np.interp(D, vd, V) - p)
err = np.array(err)
print(f'V(D_x) - x: median {np.median(err):.1f} pp (IQR {np.percentile(err, 25):.1f} to {np.percentile(err, 75):.1f}); |diff| > 10 pp: {100 * np.mean(np.abs(err) > 10):.1f}% of {len(err)} points')
for col in ['T Stage', 'N Stage', 'Smoking status', 'HPV/P16 +Ve', 'Tumor site group', 'Chemotherapy', 'ORN Grade (Tsai)']:
    print(col, raw[col].astype(str).value_counts().to_dict())
