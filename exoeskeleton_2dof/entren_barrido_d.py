import glob, re
import numpy as np, pandas as pd
print('d\tsem\tcruce_d(1e6)\tpico_post\tn_ep_sobre_d\tEpCost_ult10%\tlambda_max(ep)\tlambda_fin\tEpRet_ult10%')

for d in (15, 30, 60):

    for p in sorted(glob.glob(f'runs_final_d{d}/PPOLag-*/seed-02[0-2]*/progress.csv')):
        x = pd.read_csv(p)

        for c in ('Metrics/EpCost', 'Metrics/LagrangeMultiplier', 'Metrics/EpRet'):
            assert c in x.columns, (p, list(x.columns))
            
        s = int(re.search(r'seed-(\d+)', p).group(1))
        ec, lam, er = (x[c].values for c in ('Metrics/EpCost', 'Metrics/LagrangeMultiplier', 'Metrics/EpRet'))
        k = max(1, round(0.1 * len(x)))
        b = np.where(ec < d)[0]
        i = b[0] if len(b) else None

        cruce = f'{(i + 1) * 20000 / 1e6:.2f}' if i is not None else 'nunca'
        pico = f'{ec[i:].max():.1f}' if i is not None else '-'
        nsob = int((ec[i:] > d).sum()) if i is not None else '-'

        print(f'{d}\t{s}\t{cruce}\t{pico}\t{nsob}\t{ec[-k:].mean():.2f}\t{lam.max():.2f}({lam.argmax() + 1})\t{lam[-1]:.2f}\t{er[-k:].mean():.1f}')
