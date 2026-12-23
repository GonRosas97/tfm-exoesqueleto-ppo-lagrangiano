#!/usr/bin/env python3
"""Figura: curvas de entrenamiento de las corridas finales (semillas 30-34).
(a) retorno sin penalizacion, (b) costo del algoritmo (EpCost), (c) multiplicador de Lagrange (solo PPO-Lag).
"""
import argparse, glob, os, re, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("dir_lag"); ap.add_argument("dir_ppo")
ap.add_argument("--w", type=float, default=10**0.5, help="w de PPO (3,16)")
ap.add_argument("--d", type=float, default=15.0)
ap.add_argument("--steps_epoch", type=int, default=20000)
ap.add_argument("--semillas", type=int, nargs="+", default=[30, 31, 32, 33, 34])
ap.add_argument("--out", default="fig_entrenamiento_final.png")
a = ap.parse_args()

def col(df, *claves):
    for c in df.columns:
        if all(k.lower() in c.lower() for k in claves): return c
    return None

def cargar(d):
    out = {}
    for f in glob.glob(os.path.join(d, "**", "progress.csv"), recursive=True):
        m = re.search(r"seed-0*(\d+)", f)
        if m and int(m.group(1)) in a.semillas:
            out[int(m.group(1))] = pd.read_csv(f)
    return dict(sorted(out.items()))

lag, ppo = cargar(a.dir_lag), cargar(a.dir_ppo)
print("PPOLag:", list(lag), "| PPO:", list(ppo))
if not lag or not ppo:
    sys.exit("No se encontraron progress.csv de las semillas %s" % a.semillas)
ejemplo = next(iter(lag.values()))
print("Columnas:", list(ejemplo.columns))
cr, cc, cm = col(ejemplo, "EpRet"), col(ejemplo, "EpCost"), col(ejemplo, "Lagrange")
print("EpRet:", cr, "| EpCost:", cc, "| lambda:", cm)

def serie(df, tipo, w=0.0):
    ret = df[col(df, "EpRet")].to_numpy(float); cos = df[col(df, "EpCost")].to_numpy(float)
    c = col(df, "TotalEnvSteps")
    x = df[c].to_numpy(float) / 1e6 if c else (np.arange(len(df)) + 1) * a.steps_epoch / 1e6
    return x, {"ret": ret + w * cos, "cost": cos}[tipo]

col_lag, col_ppo = "#1f77b4", "#d62728"
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for runs, w, color, nombre in ((lag, 0.0, col_lag, "PPO-Lagrangiano (d = 15)"), (ppo, a.w, col_ppo, "PPO con penalización fija (w = 3,16)")):
    for k, tipo in enumerate(("ret", "cost")):
        Y = []
        for s, df in runs.items():
            x, y = serie(df, tipo, w if tipo == "ret" else 0.0); Y.append(y)
            ax[k].plot(x, y, color=color, alpha=0.25, lw=0.8)
        n = min(len(y) for y in Y); Y = np.array([y[:n] for y in Y])
        ax[k].plot(x[:n], Y.mean(0), color=color, lw=2, label=nombre)
if cm:
    for s, df in lag.items():
        ax[2].plot(serie(df, "cost")[0], df[col(df, "Lagrange")], color=col_lag, alpha=0.5, lw=1,
                   label="semilla %d" % s)
    ax[2].legend(fontsize=7, frameon=False)
else:
    ax[2].text(0.5, 0.5, "sin columna de λ", ha="center", transform=ax[2].transAxes)

ax[1].axhline(a.d, color="k", ls="--", lw=1); ax[1].text(0.02, a.d * 1.15 + 0.5, "d = 15", fontsize=8, transform=ax[1].get_yaxis_transform())
ax[1].set_yscale("symlog", linthresh=10); ax[1].set_ylim(0, 650)
ax[1].set_yticks([0, 5, 15, 50, 100, 300, 600]); ax[1].set_yticklabels(["0", "5", "15", "50", "100", "300", "600"])
ax[0].set_ylim(-1500, 700)

mn = min(serie(df, "ret", 0.0)[1].min() for df in lag.values())

ax[0].text(0.97, 0.55, "mínimo inicial ≈ %d\n(fuera de escala)" % round(mn, -3), fontsize=7, ha="right", transform=ax[0].transAxes)
ax[0].set_title("(a) Retorno sin penalización"); ax[1].set_title("(b) Costo del algoritmo (EpCost)"); ax[2].set_title("(c) Multiplicador λ (PPO-Lagrangiano)")
ax[0].set_ylabel("retorno por episodio"); ax[1].set_ylabel("costo por episodio"); ax[2].set_ylabel("λ")

for x_ in ax:
    x_.set_xlabel("pasos de entrenamiento (10⁶)"); x_.grid(alpha=0.3)
ax[0].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(a.out, dpi=200)

print("Guardada", a.out)