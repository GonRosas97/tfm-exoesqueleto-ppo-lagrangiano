"""Duracion de zancada (T05) a partir de la fuerza vertical de cada plataforma."""
import glob, os, re, sys
import numpy as np
import pandas as pd

CARPETA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "51subjs")
UMBRAL_N = 50.0              # contacto: Fy cruza este valor hacia arriba
T_MIN, T_MAX = 0.6, 2.0      # zancadas plausibles (s); descarta falsos contactos

filas = []
todos = [p for p in glob.glob(os.path.join(CARPETA, "**", "*"), recursive=True) if os.path.isfile(p)]
archivos = sorted(p for p in todos
                  if re.search(r"walkT05[_]?grf.*\.(txt|csv)$", os.path.basename(p), re.I))
if not archivos:
    sys.exit(f"Sin archivos T05 grf en {CARPETA} (existe: {os.path.isdir(CARPETA)}).\n"
             f"Ejemplos grf: {[os.path.basename(p) for p in todos if 'grf' in p.lower()][:8]}")
print(f"Archivos: {len(archivos)}")

for ruta in archivos:
    df = pd.read_csv(ruta, sep=r"\s+")
    col_t = [c for c in df.columns if c.lower().startswith("time")]
    col_fy = [c for c in df.columns if re.fullmatch(r"fy\d*", c, re.I)]
    if not col_t or not col_fy:
        sys.exit(f"Columnas no reconocidas en {ruta}: {list(df.columns)}")
    t = df[col_t[0]].to_numpy(float) / 300.0   # muestras -> segundos (300 Hz)
    fila = {"sujeto": int(re.search(r"WBDS(\d+)", os.path.basename(ruta)).group(1))}
    for c in col_fy:
        apoyo = df[c].to_numpy(float) > UMBRAL_N
        contactos = t[1:][apoyo[1:] & ~apoyo[:-1]]
        d = np.diff(contactos)
        d = d[(d > T_MIN) & (d < T_MAX)]
        fila[c] = np.median(d) if d.size else np.nan
        fila[f"n_{c}"] = d.size
    filas.append(fila)

res = pd.DataFrame(filas).set_index("sujeto")
cols = [c for c in res.columns if not c.startswith("n_")]
print(res.round(3).to_string())
T = res[cols].mean(axis=1)
dif = res[cols].max(axis=1) - res[cols].min(axis=1)
print(f"\nSujetos: {T.count()}")
print(f"Zancada media: {T.mean():.3f} s  DE: {T.std():.3f}  min: {T.min():.3f}  max: {T.max():.3f}")
print(f"Frecuencia: {1 / T.mean():.3f} Hz")
print("Revisar (plataformas difieren > 0,05 s):", list(res.index[dif > 0.05]))
