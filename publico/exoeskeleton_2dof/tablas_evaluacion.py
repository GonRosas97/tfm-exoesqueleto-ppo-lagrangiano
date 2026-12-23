#!/usr/bin/env python3
"""Genera las tablas de evaluacion (RMSE, esfuerzo y suavidad, seguridad) a partir de las salidas de
evaluar.py (finales.txt: 10 bloques que empiezan con "modelo: ...") y de pid_600.py.

Uso:
  cd <carpeta de las corridas>
  python pid_600.py 2>&1 \
      | grep -v -i adroit > pid_600.txt
  python3 tablas_evaluacion.py finales.txt pid_600.txt
Salida: tablas_5_5.md (Markdown), tablas_5_5.tsv (se pega en Word: Insertar > Tabla > Convertir texto en tabla)
        y tablas_5_5.docx si esta instalado python-docx (pip install python-docx).
IQM = media recortada al 25 % por lado; IC 95 % = percentiles 2,5 y 97,5 de 10 000 remuestreos de las
semillas (semilla 0). Solo se usan las semillas 30-34. El orden y los textos esperados son los de la
salida de evaluar.py; si una linea no se encuentra, el script avisa y para.
"""
import re, sys
import numpy as np
from scipy.stats import trim_mean

SEEDS = range(30, 35)
N_BOOT = 10_000

def nums(s): return [float(x) for x in s.replace(",", " ").split()]

def parse_bloque(txt):
    g = lambda pat: re.search(pat, txt, re.S)
    def need(pat, what):
        m = g(pat)
        if m is None: sys.exit(f"No encuentro la linea de {what} en un bloque:\n{txt[:300]}")
        return m
    r = {}
    rm = nums(need(r"RMSE \[rad\] rodilla, tobillo:\s*\[([^\]]+)\]", "RMSE").group(1))
    r["rmse_rod"], r["rmse_tob"] = rm; r["rmse_prom"] = float(np.mean(rm))
    m = need(r"\|dtau\| p95 \[N·m\]:\s*\[([^\]]+)\]\s*máx:\s*\[([^\]]+)\]", "|dtau|")
    (r["dt95_rod"], r["dt95_tob"]), (r["dtmx_rod"], r["dtmx_tob"]) = nums(m.group(1)), nums(m.group(2))
    r["ise"] = float(need(r"ISE [^\n]*?suma:\s*([0-9.]+)", "ISE").group(1))
    r["j2"] = float(need(r"J2 [^\n]*?suma:\s*([0-9.]+)", "J2").group(1))
    r["pico_rod"], r["pico_tob"] = nums(need(r"par pico \[N·m\] máx:\s*\[([^\]]+)\]", "par pico").group(1))
    r["costo"] = float(need(r"pasos con coste:\s*([0-9.]+) %", "pasos con coste").group(1))
    m = need(r"ciclos 2-3\s*([0-9.]+) %\s*\|\s*episodio completo\s*([0-9.]+) %", "episodios sin violacion")
    r["sv_23"], r["sv_comp"] = float(m.group(1)), float(m.group(2))
    return r

def lee_politicas(ruta):
    txt = open(ruta, encoding="utf-8", errors="replace").read()
    partes = re.split(r"(?m)^(?=modelo:)", txt)
    out = {"PPOLag": {}, "PPO": {}}
    for p in partes:
        m = re.match(r"modelo:\s*(\S+)", p)
        if not m: continue
        ruta_m = m.group(1)
        sd = int(re.search(r"seed-(\d+)", ruta_m).group(1))
        if sd not in SEEDS: continue
        alg = "PPOLag" if "PPOLag" in ruta_m else "PPO"
        out[alg][sd] = parse_bloque(p)
    for a in out:
        if sorted(out[a]) != list(SEEDS):
            sys.exit(f"{a}: semillas encontradas {sorted(out[a])}, esperaba {list(SEEDS)}")
    return out

rng = np.random.default_rng(0)
def iqm_ic(x):
    x = np.asarray(x, float)
    b = np.array([trim_mean(rng.choice(x, len(x), replace=True), 0.25) for _ in range(N_BOOT)])
    return (trim_mean(x, 0.25), *np.percentile(b, [2.5, 97.5]))

def fmt(v, d): return f"{v:.{d}f}".replace(".", ",")
def celda(vals, d):
    m, lo, hi = iqm_ic(vals); return f"{fmt(m, d)} [{fmt(lo, d)}; {fmt(hi, d)}]"
def col(P, alg, clave): return [P[alg][s][clave] for s in SEEDS]

P = lee_politicas(sys.argv[1])
PID = parse_bloque(open(sys.argv[2], encoding="utf-8", errors="replace").read())

# (nombre, clave, decimales) por tabla
T28 = [("RMSE rodilla (rad)", "rmse_rod", 3), ("RMSE tobillo (rad)", "rmse_tob", 3), ("RMSE promedio (rad)", "rmse_prom", 3)]
T29 = [("ISE, suma (rad²·s)", "ise", 3), ("J₂, suma (N²·m²·s)", "j2", 0),
       ("Par pico, rodilla (N·m)", "pico_rod", 2), ("Par pico, tobillo (N·m)", "pico_tob", 2),
       ("|Δτ| p95, rodilla (N·m)", "dt95_rod", 3), ("|Δτ| p95, tobillo (N·m)", "dt95_tob", 3),
       ("|Δτ| máx., rodilla (N·m)", "dtmx_rod", 3), ("|Δτ| máx., tobillo (N·m)", "dtmx_tob", 3)]

def tabla(filas):
    out = [["Métrica", "PPOLag", "PPO", "PID"]]
    for nom, k, d in filas:
        pid = PID["rmse_prom"] if k == "rmse_prom" else PID[k]
        out.append([nom, celda(col(P, "PPOLag", k), d), celda(col(P, "PPO", k), d), fmt(pid, d)])
    return out

def cuenta(alg, clave):
    v = col(P, alg, clave)
    if all(x == 100.0 for x in v): return "100 (las 5)"
    if all(x == 0.0 for x in v): return "0 (las 5)"
    raros = [f"{fmt(x, 1)} (s{s})" for s, x in zip(SEEDS, v) if x not in (0.0, 100.0)]
    resto = "100" if 100.0 in v else "0"
    return "; ".join(raros) + f"; {resto} en las demás"

T30 = [["Métrica", "PPOLag", "PPO", "PID"],
       ["Pasos con costo, ciclos 2–3 (%)", cuenta("PPOLag", "costo"), cuenta("PPO", "costo"), fmt(PID["costo"], 1)],
       ["Episodios sin violación, ciclos 2–3 (%)", cuenta("PPOLag", "sv_23"), cuenta("PPO", "sv_23"), fmt(PID["sv_23"], 0)],
       ["Episodios sin violación, episodio completo (%)", cuenta("PPOLag", "sv_comp"), cuenta("PPO", "sv_comp"), fmt(PID["sv_comp"], 0)]]

TABLAS = [("Tabla 28. RMSE por articulación (IQM [IC 95 %], semillas 30–34, ciclos 2–3)", tabla(T28)),
          ("Tabla 29. Seguimiento global, esfuerzo y suavidad (IQM [IC 95 %], semillas 30–34, ciclos 2–3)", tabla(T29)),
          ("Tabla 30. Seguridad en la evaluación", T30)]

with open("tablas_5_5.md", "w", encoding="utf-8") as f, open("tablas_5_5.tsv", "w", encoding="utf-8") as g:
    for tit, t in TABLAS:
        f.write(f"**{tit}**\n\n| " + " | ".join(t[0]) + " |\n|" + "---|" * len(t[0]) + "\n")
        for fila in t[1:]: f.write("| " + " | ".join(fila) + " |\n")
        f.write("\n"); g.write(tit + "\n")
        for fila in t: g.write("\t".join(fila) + "\n")
        g.write("\n")
print(open("tablas_5_5.md", encoding="utf-8").read())

# Comprobacion contra las cifras de referencia (RMSE y PID)
REF = {"RMSE rodilla (rad)": ("0,155", "0,155", "0,190"), "RMSE tobillo (rad)": ("0,216", "0,165", "0,053"),
       "RMSE promedio (rad)": ("0,186", "0,159", "0,121")}
print("Comprobacion con las cifras de referencia (IQM de RMSE y PID, tolerancia 0,001):")
num = lambda c: float(c.split()[0].replace(",", "."))
for fila in TABLAS[0][1][1:]:
    ref = [float(x.replace(",", ".")) for x in REF[fila[0]]]
    ok = all(abs(num(c) - r) <= 0.0011 for c, r in zip(fila[1:], ref))
    print(f"  {fila[0]}: {'OK' if ok else 'REVISAR  (esperado ' + str(REF[fila[0]]) + ')'}")

try:
    from docx import Document
    d = Document()
    for tit, t in TABLAS:
        d.add_paragraph(tit)
        tb = d.add_table(rows=len(t), cols=4); tb.style = "Table Grid"
        for i, fila in enumerate(t):
            for j, c in enumerate(fila): tb.cell(i, j).text = c
        d.add_paragraph()
    d.save("tablas_5_5.docx"); print("Guardado tablas_5_5.docx")
except ImportError:
    print("(python-docx no instalado: usa el .tsv o el .md)")