"""ajuste_coeficientes.py

Objetivo: obtener los coeficientes de la serie de Fourier de la referencia de marcha.

Datos: dataset público de Fukuchi et al. (2018), https://peerj.com/articles/4640/
Se usa la marcha en banda a velocidad
cómoda ("*walkT05ang.txt"), pierna izquierda, plano sagital (columnas Z), media de los sujetos.

Uso (desde exoeskeleton_2dof/):
    python ajuste_coeficientes.py
Escribe coeficientes_fourier.json junto a referencia.py. Importarlo NO ejecuta nada.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fourier import ajustar_fourier, fourier, rmse, fourier_derivadas

# ---- Configuración ----
# Carpeta con los *walkT05ang.txt de Fukuchi (en la raíz del repositorio)
RUTA_DATOS = Path(__file__).resolve().parents[1] / "51subjs"
PATRON = "*walkT05ang.txt"
COLUMNAS = {"Rodilla": "LKneeAngleZ", "Tobillo": "LAnkleAngleZ"}
N = 6                  # armónicos (Parseval: explican ≈99 % de la varianza)
LAMBDA = 0.0           # regularización del jerk (0 = ajuste normal)
RUTA_JSON = Path(__file__).with_name("coeficientes_fourier.json")


def carga_datos(ruta=RUTA_DATOS, patron=PATRON, columnas=COLUMNAS):
    """Curva media (101 puntos) de todos los sujetos para cada articulación."""
    archivos = sorted(Path(ruta).rglob(patron))
    if not archivos:
        raise FileNotFoundError(f"No hay archivos {patron} en {ruta}")
    curvas = {art: [] for art in columnas}
    for archivo in archivos:
        df = pd.read_csv(archivo, sep="\t")
        for art, col in columnas.items():
            curvas[art].append(df[col].to_numpy())
    print(f"{patron}: {len(archivos)} participantes")
    return {art: np.mean(c, axis=0) for art, c in curvas.items()}


def ajustar_todo(curvas, n=N, lam=LAMBDA):
    """Coeficientes y RMSE de cada articulación."""
    coefs = {}
    for art, q in curvas.items():
        a0, an, bn = ajustar_fourier(q, n, lam)
        coefs[art] = {"a0": float(a0), "an": an.tolist(), "bn": bn.tolist(),
                      "rmse": float(rmse(q, a0, an, bn))}
    return coefs


def tabla_armonicos(curvas, k_max=10, T_c=2.0, dt=0.001):
    """Varianza explicada (Parseval), RMSE, error máx. y jerk para N = 1…k_max."""
    tt = np.arange(0, T_c, dt)
    w = 2 * np.pi / T_c
    filas = []
    for nombre, q in curvas.items():
        _, an, bn = ajustar_fourier(q, k_max)
        energia = (an**2 + bn**2) / 2
        acumulado = 100 * np.cumsum(energia) / np.var(q[:-1])
        phi = 2 * np.pi * np.linspace(0, 1, len(q))
        for k in range(1, k_max + 1):
            a0k, ank, bnk = ajustar_fourier(q, k)
            dddq = fourier_derivadas(w * tt, w, {"a0": a0k, "an": ank, "bn": bnk})[3]
            J = 0.5 * np.sum(np.deg2rad(dddq) ** 2) * dt        # ½∫q⃛² dt, rad²/s⁵
            err = fourier(phi, a0k, ank, bnk) - q
            filas.append({"articulación": nombre, "N": k,
                          "varianza [%]": acumulado[k - 1],
                          "RMSE [°]": rmse(q, a0k, ank, bnk),
                          "error máx. [°]": np.abs(err).max(),
                          "J_jerk [rad²/s⁵]": J})
    return pd.DataFrame(filas).pivot(index="N", columns="articulación")


def graficar(curvas, coefs, ruta_png="ajuste_fourier.png"):
    import matplotlib.pyplot as plt
    ciclo = np.linspace(0, 100, 101)
    phi = 2 * np.pi * ciclo / 100
    fig, ejes = plt.subplots(len(curvas), 1, figsize=(8, 3.5 * len(curvas)), sharex=True)
    for eje, (art, q) in zip(np.atleast_1d(ejes), curvas.items()):
        c = coefs[art]
        eje.plot(ciclo, q, ".", ms=3, alpha=0.6, label="datos (media)")
        eje.plot(ciclo, fourier(phi, c["a0"], c["an"], c["bn"]), "-", label=f"Fourier N={N}")
        eje.set_ylabel(f"{art} [°]")
        eje.grid(alpha=0.3)
        eje.legend(fontsize=8)
    eje.set_xlabel("% del ciclo de marcha")
    plt.tight_layout()
    plt.savefig(ruta_png, dpi=150)
    plt.show()


if __name__ == "__main__":
    curvas = carga_datos()
    coefs = {"T05": ajustar_todo(curvas)}
    print(f"\nRMSE [°] con N = {N}, λ = {LAMBDA}")
    print(pd.DataFrame({art: {"RMSE": c["rmse"]} for art, c in coefs["T05"].items()}).round(2))

    with open(RUTA_JSON, "w", encoding="utf-8") as f:
        json.dump(coefs, f, indent=2)
    print("Coeficientes guardados en", RUTA_JSON)

    tabla = tabla_armonicos(curvas)
    print(tabla.round(2).to_string())
    tabla.to_csv("armonicos_varianza_rmse.csv")
    graficar(curvas, coefs["T05"])
