"""
Archivo utlizado para generar las gráficas del presupuesto.
"""
import glob, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

D = 15.0
PRESUPUESTOS = [('1M', '1·10⁶'), ('3M', '3·10⁶'), ('6M', '6·10⁶')]
COLORES = ['#0072B2', '#D55E00', '#009E73']      # s0, s1, s2 (distinguibles en escala de grises)
YLIM_ZOOM = (-500, 650)

def col(d, subcad):
    c = [k for k in d.columns if subcad in k]
    if not c:
        sys.exit(f'No hay columna con "{subcad}": {list(d.columns)[:8]}...')
    return c[0]

def coma(x, _):
    s = f'{x:g}'
    return s.replace('.', ',')

fig, ax = plt.subplots(3, 3, figsize=(12, 8.5), sharey='row')

for j, (tag, etiqueta) in enumerate(PRESUPUESTOS):
    archivos = sorted(glob.glob(f'runs_d15_{tag}/*/seed-*/progress.csv'))

    if len(archivos) != 3:
        sys.exit(f'runs_d15_{tag}: se esperaban 3 corridas y hay {len(archivos)}')

    for i, f in enumerate(archivos):
        d = pd.read_csv(f)
        pasos = d[col(d, 'TotalEnvSteps')].values / 1e6
        ret = d[col(d, 'EpRet')].values
        cos = d[col(d, 'EpCost')].values
        semilla = int(f.split('/')[2][5:8])
        kw = dict(color=COLORES[i], lw=1.0, label=f's{semilla}')
        ax[0, j].plot(pasos, ret, **kw)
        ax[1, j].plot(pasos, ret, **kw)
        ax[2, j].plot(pasos, cos, **kw)

    ax[0, j].set_title(f'{etiqueta} pasos', fontsize=12)
    ax[1, j].set_ylim(*YLIM_ZOOM)
    ax[2, j].set_yscale('symlog', linthresh=1)
    ax[2, j].set_ylim(0, 1000)
    ax[2, j].axhline(D, color='k', ls='--', lw=1.0, label=f'd = {D:g}'.replace('.', ','))
    ax[2, j].set_xlabel('Pasos de entrenamiento (millones)')

    for r in range(3):
        ax[r, j].set_xlim(0, pasos.max())
        ax[r, j].grid(alpha=0.25)
        ax[r, j].xaxis.set_major_formatter(FuncFormatter(coma))

ax[0, 0].set_ylabel('Retorno por episodio')
ax[1, 0].set_ylabel('Retorno (ampliado)')
ax[2, 0].set_ylabel('Costo por episodio')

for r in range(2):
    for j in range(3):
        ax[r, j].yaxis.set_major_formatter(FuncFormatter(coma))

h, l = ax[2, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, fontsize=10, frameon=False)
fig.suptitle('Entrenamiento de PPO-Lagrangiano por presupuesto (d = 15, límites finales; semillas 0, 1 y 2)', fontsize=12)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig('figura1_presupuesto.png', dpi=300)
fig.savefig('figura1_presupuesto.pdf')

print('guardadas: figura1_presupuesto.png y figura1_presupuesto.pdf')