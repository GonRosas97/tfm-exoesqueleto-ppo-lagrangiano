"""dinamica_inversa.py
Dinámica inversa de la referencia de Fourier: τ = M(q)q̈ + C(q,q̇)q̇ + G(q) + B q̇.
Sirve para la referencia media y por sujeto, para varios T_c. Pierna izquierda, T05.
Convención de la planta (referencia.py): q1 = −θ, q2 = π/2 + α.
"""
import numpy as np
import pandas as pd

from dynamics import ExoParams, M_matrix, C_matrix, G_vector
from fourier import ajustar_fourier
from referencia import ref_completa
from ajuste_coeficientes import RUTA_DATOS, PATRON, COLUMNAS, N

T_CS = (1.0, 2.0)
DT = 0.001                           # 1 ms
PASO_CONTROL = int(0.01 / DT)        # 10 ms

P = ExoParams()
B = np.diag([P.b1, P.b2])


def evaluar_ciclo(cR, cT, T_c, dt=DT):
    """q, q̇, q̈ de un ciclo completo en coordenadas de la planta; cada una (N, 2)."""
    t = np.arange(0, T_c, dt)                  # un ciclo, sin repetir el final
    return ref_completa(t, T_c, cR, cT)


def dinamica_inversa(Q, QD, QDD, p=P, solo_gravedad=False):
    """τ (N, 2) en N·m."""
    if solo_gravedad:
        return np.array([G_vector(q, p) for q in Q])
    Bp = np.diag([p.b1, p.b2])
    return np.array([M_matrix(q, p) @ qdd + C_matrix(q, qd, p) @ qd + G_vector(q, p) + Bp @ qd
                     for q, qd, qdd in zip(Q, QD, QDD)])


def resumen(Q, QD, TAU):
    """Cantidades que van a la tabla de restricciones."""
    dtau = np.abs(np.diff(TAU[::PASO_CONTROL], axis=0)).max(0)
    return dict(q1_min=Q[:, 0].min(), q1_max=Q[:, 0].max(),
                q2_min=Q[:, 1].min(), q2_max=Q[:, 1].max(),
                qd1=np.abs(QD[:, 0]).max(), qd2=np.abs(QD[:, 1]).max(),
                tau1=np.abs(TAU[:, 0]).max(), tau2=np.abs(TAU[:, 1]).max(),
                dtau1=dtau[0], dtau2=dtau[1])


def comprobar_referencia(T_c=2.0):
    """Referencia media. Con T_c = 2 y la convención nueva debe dar |τ| máx ≈ 12,74 / 2,14 N·m."""
    from referencia import COEFS_RODILLA, COEFS_TOBILLO
    Q, QD, QDD = evaluar_ciclo(COEFS_RODILLA, COEFS_TOBILLO, T_c)
    TAU = dinamica_inversa(Q, QD, QDD)
    GRAV = dinamica_inversa(Q, QD, QDD, solo_gravedad=True)
    print("forma:", Q.shape)
    print("rango q [rad] mín:", Q.min(0).round(3), " máx:", Q.max(0).round(3))
    print("rango q [°]   mín:", np.degrees(Q.min(0)).round(1), " máx:", np.degrees(Q.max(0)).round(1))
    print("|q̇| máx [rad/s]:", np.abs(QD).max(0).round(2))
    print("|τ| máx [N·m]:", np.abs(TAU).max(0).round(2), " solo gravedad:", np.abs(GRAV).max(0).round(2))
    print("|Δτ| máx por 10 ms [N·m]:", np.abs(np.diff(TAU[::PASO_CONTROL], axis=0)).max(0).round(2),
          " por 1 ms:", np.abs(np.diff(TAU, axis=0)).max(0).round(3))

    esc = np.array([30.0, 5.0])
    tau_rms  = np.sqrt(np.mean(TAU**2, axis=0))
    dtau_rms = np.sqrt(np.mean(np.diff(TAU[::PASO_CONTROL], axis=0)**2, axis=0))
    C_tau    = np.sum((tau_rms / esc)**2)
    C_delta  = np.sum((dtau_rms / esc)**2)
    print("tau_rms [N·m]:", tau_rms.round(3), " dtau_rms por 10 ms:", dtau_rms.round(4))
    print("C_tau:", C_tau, " C_delta:", C_delta)


def carga_datos(columnas=COLUMNAS, t_cs=T_CS):
    """Ajusta Fourier (N armónicos) a cada sujeto y calcula sus cantidades para cada T_c."""
    archivos = sorted(RUTA_DATOS.rglob(PATRON))
    if not archivos:
        raise FileNotFoundError(f"No hay archivos {PATRON} en {RUTA_DATOS}")
    filas = []
    for archivo in archivos:
        datos = pd.read_csv(archivo, sep="\t")
        coefs = {}
        for art in ("Rodilla", "Tobillo"):
            a0, an, bn = ajustar_fourier(datos[columnas[art]].to_numpy(), N)
            coefs[art] = {"a0": a0, "an": an, "bn": bn}
        for T_c in t_cs:
            Q, QD, QDD = evaluar_ciclo(coefs["Rodilla"], coefs["Tobillo"], T_c)
            TAU = dinamica_inversa(Q, QD, QDD)
            filas.append(dict(sujeto=archivo.stem, T_c=T_c, **resumen(Q, QD, TAU)))
    return pd.DataFrame(filas)


def tabla_limites(res):
    """Media ± 2 DE entre sujetos, por T_c (candidatos a límites)."""
    g = res.drop(columns="sujeto").groupby("T_c")
    m, de = g.mean(), g.std()
    return pd.DataFrame({
        "q1_min (flexión)":      m["q1_min"] - 2 * de["q1_min"],
        "q1_max (hiperext.)":    m["q1_max"] + 2 * de["q1_max"],
        "q2_min (flex. plantar)": m["q2_min"] - 2 * de["q2_min"],
        "q2_max (dorsiflexión)": m["q2_max"] + 2 * de["q2_max"],
        "qd1": m["qd1"] + 2 * de["qd1"], "qd2": m["qd2"] + 2 * de["qd2"],
        "tau1": m["tau1"] + 2 * de["tau1"], "tau2": m["tau2"] + 2 * de["tau2"],
    })


if __name__ == "__main__":
    comprobar_referencia()
    res = carga_datos()
    print("\nsujetos:", res["sujeto"].nunique())
    print(res.drop(columns="sujeto").groupby("T_c").agg(["mean", "std"]).round(3).to_string())
    res.to_csv("dinamica_inversa_sujetos.csv", index=False)
    lim = tabla_limites(res)
    print(lim.round(3).T.to_string())
    lim.to_csv("limites_media_2DE.csv")
