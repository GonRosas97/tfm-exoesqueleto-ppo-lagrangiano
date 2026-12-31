"""
Figura del barrido de d: (a) RMSE promedio por valor de d; (b) frontera RMSE-costo.
"""
import re, sys, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

fin = sys.argv[1] if len(sys.argv) > 1 else 'barrido_d_eval.txt'
fout = sys.argv[2] if len(sys.argv) > 2 else 'fig_frontera_d.png'

rows = []
txt = open(fin, encoding='utf8', errors='ignore').read()

if '== runs_final_d' in txt:                       # salida cruda de evaluar.py
    N = r'(-?\d+\.?\d*)'

    for b in re.split(r'^== ', txt, flags=re.M)[1:]:

        m = re.match(r'runs_final_d(\d+)/\S+/seed-(\d+)', b)
        if not m:
            continue
        r1 = re.search(r'RMSE \[rad\] rodilla, tobillo:\s*\[\s*' + N + r'\s+' + N, b)
        c = re.search(r'pasos con coste por episodio \(600\):\s*' + N, b)
        rows.append(dict(d=int(m.group(1)), s=int(m.group(2)),
                         prom=(float(r1.group(1)) + float(r1.group(2))) / 2, costo=float(c.group(1))))
else:                                               # tabla TSV de tabla_barrido_d.py
    for ln in txt.splitlines():
        p = ln.split('\t')

        if len(p) >= 15 and p[0] in ('15', '30', '60'):
            rows.append(dict(d=int(p[0]), s=int(p[1]), prom=(float(p[2]) + float(p[3])) / 2, costo=float(p[8])))

assert len(rows) == 9, f'se esperaban 9 filas y hay {len(rows)}'

COL = {15: '#257de0', 30: '#f47230', 60: '#00b894'}   # azul, naranja, aqua (validados)
MRK = {15: 'o', 30: 's', 60: '^'}                      # forma distinta: no depende solo del color
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
coma = FuncFormatter(lambda v, _: f'{v:.2f}'.replace('.', ','))

plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={'wspace': 0.28})

def estilo(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)

# (a) RMSE promedio por d: puntos por semilla, media ± DE
estilo(a)
xs = {15: 0, 30: 1, 60: 2}
for d in (15, 30, 60):
    g = [r for r in rows if r['d'] == d]
    v = [r['prom'] for r in g]
    m, sd = st.mean(v), st.stdev(v)
    gs = sorted(g, key=lambda r: r['prom'])

    for i, r in enumerate(gs):

        a.scatter(xs[d] - 0.14, r['prom'], s=46, marker=MRK[d], color=COL[d], alpha=0.85,
                  edgecolor='white', linewidth=1.2, zorder=3)
        dy = 0
        if i > 0 and r['prom'] - gs[i - 1]['prom'] < 0.03:
            dy = 5          # el de arriba sube

        if i < len(gs) - 1 and gs[i + 1]['prom'] - r['prom'] < 0.03:
            dy = -5         # el de abajo baja

        a.annotate(f"s{r['s']}", (xs[d] - 0.14, r['prom']), xytext=(-9, dy), textcoords='offset points',
                   ha='right', va='center', fontsize=8, color=INK2)
    a.errorbar(xs[d] + 0.14, m, yerr=sd, fmt=MRK[d], ms=9, mfc='white', mec=COL[d], mew=2,
               ecolor=COL[d], elinewidth=2, capsize=4, zorder=4)
    a.annotate(f'{m:.3f}'.replace('.', ',') + f' ± {sd:.3f}'.replace('.', ','), (xs[d] + 0.14, m),
               xytext=(10, 0), textcoords='offset points', va='center', fontsize=8.5, color=INK)

a.set_xticks([0, 1, 2]); a.set_xticklabels(['d = 15', 'd = 30', 'd = 60'])
a.set_xlim(-0.65, 2.75); a.set_ylim(0, 0.62)
a.yaxis.set_major_formatter(coma)
a.set_ylabel('RMSE promedio (rad)')
a.set_title('(a) Seguimiento según d', loc='left', fontsize=10.5, color=INK)

# (b) Frontera RMSE - costo por episodio (evaluación, episodio completo de 600 pasos)
estilo(b)

for d in (15, 30, 60):
    g = [r for r in rows if r['d'] == d]
    b.axvline(d, color=COL[d], lw=1.2, ls=(0, (4, 3)), alpha=0.8, zorder=1)
    b.text(d - 1.5 if d == 15 else d + 1.5, 0.585, f'd = {d}', color=INK, fontsize=8.5,
           ha='right' if d == 15 else 'left', va='center', zorder=2)
    
    for r in g:
        b.scatter(r['costo'], r['prom'], s=46, marker=MRK[d], color=COL[d], alpha=0.85,
                  edgecolor='white', linewidth=1.2, zorder=3, clip_on=False)
    b.scatter(st.mean(r['costo'] for r in g), st.mean(r['prom'] for r in g), s=110, marker=MRK[d],
              facecolor='white', edgecolor=COL[d], linewidth=2.2, zorder=4)
    
b.set_xlim(-6, 155); b.set_ylim(0, 0.62)
b.set_xticks([0, 15, 30, 60, 100, 140])
b.yaxis.set_major_formatter(coma)
b.set_xlabel('Pasos con costo por episodio (de 600, evaluación)')
b.set_ylabel('RMSE promedio (rad)')
b.set_title('(b) Frontera rendimiento-seguridad', loc='left', fontsize=10.5, color=INK)

# Referencias (3 ciclos): PID y media de las semillas finales 30-34
REF = [('PID', 0.146, 175.3, '#666666', 'X'),
       ('PPO-Lag final', 0.185, 0.32, '#1f77b4', 'D'),
       ('PPO final', 0.170, 0.0, '#d62728', 'P')]
for nom, rmse, costo, col, mk in REF:
    a.axhline(rmse, color=col, lw=1.1, ls=':', zorder=1, label=nom)
    b.scatter(costo, rmse, s=80, marker=mk, color=col, edgecolor='white', zorder=5,
              clip_on=False, label=nom)
a.legend(loc='upper right', fontsize=8, frameon=False)
b.legend(loc='center right', fontsize=8, frameon=False)
b.set_xlim(-6, 185); b.set_xticks([0, 15, 30, 60, 100, 140, 175])

fig.savefig(fout, dpi=300, bbox_inches='tight', facecolor='white')

for d in (15, 30, 60):
    v = [r['prom'] for r in rows if r['d'] == d]
    print(f'd={d}: RMSE promedio {st.mean(v):.3f} ± {st.stdev(v):.3f}')
    
print('guardada', fout)