"""
Tabla de la evolución de lambda (PPO-Lagrangiano) en épocas elegidas.
"""
import glob, sys, os, statistics as st
import pandas as pd

raiz = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '.')
fout = sys.argv[2] if len(sys.argv) > 2 else 'tabla_lambda.txt'
GRUPOS = {15: 'runs_final_d15', 30: 'runs_final_d30', 60: 'runs_final_d60'}
SEEDS = (20, 21, 22)
EPOCAS = (10, 25, 50, 75, 100, 125, 150)       
COL = 'Metrics/LagrangeMultiplier'
f = lambda v: f'{v:.2f}'.replace('.', ',')

lineas = []
cab = ['d', 'semilla'] + [f'ép. {e}' for e in EPOCAS] + ['máx. (época)']
lineas.append('\t'.join(cab))
resumen = {}
for d, carpeta in GRUPOS.items():
    filas = []
    for s in SEEDS:
        pat = os.path.join(raiz, carpeta, '*', f'seed-{s:03d}-*', 'progress.csv')
        hits = glob.glob(pat)
        assert len(hits) == 1, f'{pat}: {len(hits)} coincidencias'
        lam = pd.read_csv(hits[0])[COL].astype(float).tolist()
        if len(lam) != 150:
            print(f'AVISO d={d} s={s}: {len(lam)} épocas (no 150)')
        vals = [lam[e - 1] for e in EPOCAS]
        m = max(lam); em = lam.index(m) + 1
        filas.append(vals)
        lineas.append('\t'.join([str(d), str(s)] + [f(v) for v in vals] + [f'{f(m)} ({em})']))
    resumen[d] = filas
lineas.append('')
lineas.append('Media ± DE (n-1) por d')
lineas.append('\t'.join(['d', ''] + [f'ép. {e}' for e in EPOCAS]))
for d, filas in resumen.items():
    celdas = []
    for j in range(len(EPOCAS)):
        v = [r[j] for r in filas]
        celdas.append(f'{f(st.mean(v))} ± {f(st.stdev(v))}')
    lineas.append('\t'.join([str(d), ''] + celdas))
txt = '\n'.join(lineas)
print(txt)
open(fout, 'w', encoding='utf8').write(txt + '\n')
print('guardada', fout)