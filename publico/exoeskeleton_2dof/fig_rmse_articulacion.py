#!/usr/bin/env python3
"""
 RMSE por articulación de PPOLag y PPO (semillas 30-34) frente al PID.

Cada punto es una semilla (promedio de 30 episodios, ciclos 2-3, politica determinista,
epoch-150.pt); el rombo es el IQM y la barra su IC 95 % por bootstrap (10 000 replicas,
remuestreo de semillas). La linea discontinua es el PID.

Salida: fig_rmse_articulacion.png y tabla_rmse.txt
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import trim_mean

# --- Datos de la evaluación final: RMSE en rad -----------------------------------------
SEEDS = [30, 31, 32, 33, 34]
RMSE = {
    "PPOLag": {"rod": [0.166, 0.035, 0.169, 0.337, 0.132],
               "tob": [0.243, 0.134, 0.220, 0.243, 0.185]},
    "PPO":    {"rod": [0.093, 0.315, 0.083, 0.286, 0.084],
               "tob": [0.153, 0.215, 0.135, 0.205, 0.134]},
}
PID = {"rod": 0.190, "tob": 0.053}
PID["prom"] = (PID["rod"] + PID["tob"]) / 2          # = 0,1215 -> 0,121 del PID
COL = {"PPOLag": "#1f77b4", "PPO": "#d62728"}        # mismos colores que la Figura 9
NOMBRE = {"PPOLag": "PPO-Lagrangiano", "PPO": "PPO con penalización fija"}
N_BOOT, SEMILLA_BOOT = 10_000, 0

if len(sys.argv) > 1:                                 # opcional: leer de un CSV
    import csv
    RMSE = {a: {"rod": [], "tob": []} for a in ("PPOLag", "PPO")}
    for f in csv.DictReader(open(sys.argv[1])):
        RMSE[f["alg"]]["rod"].append(float(f["rod"]))
        RMSE[f["alg"]]["tob"].append(float(f["tob"]))

for a in RMSE:
    RMSE[a]["prom"] = [(r + t) / 2 for r, t in zip(RMSE[a]["rod"], RMSE[a]["tob"])]


def iqm_ic(x, rng):
    """IQM y IC 95 % (percentiles) remuestreando las semillas."""
    x = np.asarray(x, float)
    boot = np.array([trim_mean(rng.choice(x, len(x), replace=True), 0.25)
                     for _ in range(N_BOOT)])
    return trim_mean(x, 0.25), *np.percentile(boot, [2.5, 97.5])


rng = np.random.default_rng(SEMILLA_BOOT)
resumen = {a: {k: iqm_ic(v, rng) for k, v in RMSE[a].items()} for a in RMSE}



TIT = {"rod": "(a) Rodilla", "tob": "(b) Tobillo", "prom": "(c) Promedio de las dos"}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), sharey=False)
for j, k in enumerate(("rod", "tob", "prom")):
    for i, a in enumerate(("PPOLag", "PPO")):
        x0 = i
        v = RMSE[a][k]
        jit = np.linspace(-0.12, 0.12, len(v))
        ax[j].scatter(x0 + jit, v, s=16, color=COL[a], alpha=0.45, zorder=2)
        m, lo, hi = resumen[a][k]
        ax[j].errorbar(x0, m, yerr=[[m - lo], [hi - m]], fmt="D", color=COL[a],
                       ms=7, capsize=4, lw=1.8, zorder=3)
    ax[j].axhline(PID[k], color="0.35", ls="--", lw=1.2, label="PID")
    ax[j].set_xticks([0, 1])
    ax[j].set_xticklabels(["PPOLag", "PPO"])
    ax[j].set_xlim(-0.6, 1.6)
    ax[j].set_ylim(0, 0.40)
    ax[j].set_title(TIT[k], fontsize=10)
    ax[j].grid(axis="y", alpha=0.3)

ax[0].set_ylabel("RMSE (rad)")
ax[0].legend(loc="upper left", fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig("fig_rmse_articulacion.png", dpi=200)

print("Guardada fig_rmse_articulacion.png")

# --- Tabla de apoyo (IQM [IC 95 %]) ----------------------------------------------------
with open("tabla_rmse.txt", "w", encoding="utf-8") as f:
    f.write("Metrica\tPPOLag\tPPO\tPID\n")

    for k, nom in (("rod", "RMSE rodilla (rad)"), ("tob", "RMSE tobillo (rad)"),
                   ("prom", "RMSE promedio (rad)")):
        c = lambda a: "{:.3f} [{:.3f}; {:.3f}]".format(*resumen[a][k]).replace(".", ",")
        f.write(f"{nom}\t{c('PPOLag')}\t{c('PPO')}\t{PID[k]:.3f}".replace(".", ",") + "\n")

print(open("tabla_rmse.txt", encoding="utf-8").read())
n_mejor = {a: sum(r < PID["rod"] for r in RMSE[a]["rod"]) for a in RMSE}

print("Semillas con RMSE de rodilla menor que el PID:", n_mejor)
print("Semillas con RMSE de tobillo menor que el PID:",
      {a: sum(t < PID["tob"] for t in RMSE[a]["tob"]) for a in RMSE})