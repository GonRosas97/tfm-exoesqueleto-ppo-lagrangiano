"""Desviacion estandar de la exploracion (sigma) durante el entrenamiento, semillas 30-34.

Ejecutar desde la carpeta de las corridas:  python fig_sigma.py
Salida: fig_sigma.png
Linea = media de las 5 semillas; banda = minimo-maximo.
"""
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PASOS_POR_EPOCA = 20000
GRUPOS = [("PPO-Lagrangiano", "runs_final_d15/PPOLag-*/seed-{s:03d}-*/progress.csv", "#1f77b4"),
          ("PPO con penalización fija", "runs_pen_w3.16_3M/PPO-*/seed-{s:03d}-*/progress.csv", "#d62728")]

fig, ax = plt.subplots(figsize=(7.5, 4))
for nombre, patron, color in GRUPOS:
    curvas = []
    for s in range(30, 35):
        hits = glob.glob(patron.format(s=s))
        assert len(hits) == 1, f"{patron.format(s=s)}: {hits}"
        curvas.append(pd.read_csv(hits[0])["Train/PolicyStd"].to_numpy())
    y = np.array(curvas)
    x = np.arange(1, y.shape[1] + 1) * PASOS_POR_EPOCA / 1e6
    ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.2, lw=0)
    ax.plot(x, y.mean(0), color=color, lw=1.6, label=nombre)
ax.set_xlabel("Pasos de entrenamiento (millones)")
ax.set_ylabel("Desviación estándar de la política, σ")
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("fig_sigma.png", dpi=250)
print("Guardada fig_sigma.png")
