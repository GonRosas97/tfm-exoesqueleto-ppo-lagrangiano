"""
Figura: barrido de w (PPO con penalización fija).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = 15.0
FRAC = 0.10  # último 10 % de las épocas (15 de 150)

import glob
BASE = "."
def _ruta(w, seed):
    pat = f"{BASE}/runs_pen_w{w}_3M/PPO-{{Exo-v0}}/seed-{seed:03d}-*/progress.csv"
    pat = pat.replace("{Exo-v0}", "[{]Exo-v0[}]")  # llaves literales para glob
    r = glob.glob(pat)
    assert len(r) == 1, (pat, r)
    return r[0]
RUNS = {w: {s: _ruta(t, s) for s in (10, 11)}
        for w, t in [(0.1, "0.1"), (0.316, "0.316"), (1.0, "1.0"),
                     (3.16, "3.16"), (10.0, "10.0")]}
SALIDA = "figura_barrido_w.png"

def final(path, w):
    df = pd.read_csv(path)
    n = max(1, int(round(len(df) * FRAC)))
    t = df.tail(n)
    ret, cost, ln = (t["Metrics/EpRet"].mean(), t["Metrics/EpCost"].mean(),
                     t["Metrics/EpLen"].mean())
    return ret + w * cost, cost, ln, len(df)


filas = []
for w, seeds in RUNS.items():
    for s, p in seeds.items():
        r, c, l, n = final(p, w)
        filas.append(dict(w=w, seed=s, ret=r, cost=c, eplen=l, epocas=n))
res = pd.DataFrame(filas)
med = res.groupby("w")[["ret", "cost", "eplen"]].mean()
med["cumple"] = med["cost"] <= D
print(res.round(2).to_string(index=False))
print()
print(med.round(2).to_string())
if (res["epocas"] != 150).any():
    print("\nAVISO: alguna corrida no tiene 150 épocas:", res["epocas"].unique())

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for a, col, ylab in [(ax[0], "cost", "Costo por episodio (EpCost)"),
                     (ax[1], "ret", "Retorno sin penalización")]:
    a.set_xscale("log")
    for w, g in res.groupby("w"):
        a.scatter([w] * len(g), g[col], s=18, color="0.55", zorder=2)
    a.plot(med.index, med[col], "-", color="C0", lw=1.4, zorder=1)
    ok = med[med["cumple"]]
    ko = med[~med["cumple"]]
    a.scatter(ok.index, ok[col], s=50, color="C0", zorder=3, label="cumple d")
    a.scatter(ko.index, ko[col], s=50, facecolors="white", edgecolors="C3",
              linewidths=1.5, zorder=3, label="no cumple d")
    a.set_xlabel("w")
    a.set_ylabel(ylab)
    a.set_xticks(list(RUNS.keys()))
    a.set_xticklabels([f"{w:g}".replace(".", ",") for w in RUNS.keys()])
    a.minorticks_off()
    a.grid(alpha=0.3)
ax[0].axhline(D, color="k", ls="--", lw=1)
ax[0].text(ax[0].get_xlim()[0] * 1.05, D * 1.4, "d = 15", fontsize=8)
ax[0].set_title("(a) Costo al final del entrenamiento", fontsize=10)
ax[1].set_title("(b) Retorno sin penalización", fontsize=10)
ax[0].legend(fontsize=8, loc="center right")
fig.tight_layout()
fig.savefig(SALIDA, dpi=200)
print("Guardada", SALIDA)