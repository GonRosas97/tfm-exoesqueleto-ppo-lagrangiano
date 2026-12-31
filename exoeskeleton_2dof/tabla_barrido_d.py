import re, sys, statistics as st

f = sys.argv[1] if len(sys.argv) > 1 else 'barrido_d_eval.txt'
txt = open(f, encoding='utf8', errors='ignore').read()
blocks = re.split(r'^== ', txt, flags=re.M)[1:]

N = r'(-?\d+\.?\d*)'

def pair(p, b):
    m = re.search(p + r'\s*\[\s*' + N + r'\s+' + N + r'\s*\]', b)
    return (float(m.group(1)), float(m.group(2))) if m else (float('nan'),) * 2

def one(p, b):
    m = re.search(p + N, b)
    return float(m.group(1)) if m else float('nan')

rows = []
for b in blocks:
    m = re.match(r'runs_final_d(\d+)/\S+/seed-(\d+)', b)
    if not m:
        continue
    d, s = int(m.group(1)), int(m.group(2))
    rod, tob = pair(r'RMSE \[rad\] rodilla, tobillo:', b)
    dr, dt = pair(r'\|dtau\| p95 \[N·m\]:', b)
    pr, pt = pair(r'par pico \[N·m\] máx:', b)
    m2 = re.search(r'(?:ventana|ciclos 2-3) ' + N + r' %\s*\|\s*episodio completo ' + N + ' %', b)
    rows.append(dict(d=d, s=s, rod=rod, tob=tob, prom=(rod + tob) / 2, dr=dr, dt=dt,
        costo=one(r'pasos con coste: ', b), costo_ep=one(r'pasos con coste por episodio \(600\): ', b),
        sv23=float(m2.group(1)) if m2 else float('nan'), svc=float(m2.group(2)) if m2 else float('nan'),
        ise=one(r'ISE .*?suma: ', b), j2=one(r'J2 .*?suma: ', b), pr=pr, pt=pt))

rows.sort(key=lambda r: (r['d'], r['s']))

print('d\tsemilla\tRMSE_rod\tRMSE_tob\tRMSE_prom\tdtau_p95_rod\tdtau_p95_tob\tpasos_costo_c23_%\tcosto_por_ep\tsin_viol_c23_%\tsin_viol_completo_%\tISE\tJ2\tpar_rod\tpar_tob')

for r in rows:
    print('\t'.join(str(x) if isinstance(x, int) else f'{x:.3f}' for x in
        [r['d'], r['s'], r['rod'], r['tob'], r['prom'], r['dr'], r['dt'], r['costo'], r['costo_ep'], r['sv23'], r['svc'], r['ise'], r['j2'], r['pr'], r['pt']]))

print('\n--- media ± DE (n-1) por d ---')

for d in sorted({r['d'] for r in rows}):
    g = [r for r in rows if r['d'] == d]
    out = [f'd={d} (n={len(g)})']
    for k in ('rod', 'tob', 'prom', 'j2', 'ise', 'costo', 'costo_ep', 'svc'):
        v = [r[k] for r in g]
        out.append(f'{k}: {st.mean(v):.3f} ± {st.stdev(v) if len(v) > 1 else 0:.3f}')
    print('  '.join(out))

print('\nbloques leídos:', len(rows))
