"""violaciones.py
Cuenta cuántas veces una simulación supera cada límite, a 1 ms (subpasos) y a 10 ms (pasos de control).

Convención del coste: un paso de control cuesta 1 si CUALQUIER subpaso de 1 ms de ese paso viola
algún límite; d = máximo de pasos con violación por episodio.
"""
import numpy as np

SUB = 10     # subpasos de 1 ms por paso de control de 10 ms


def mascaras(X, TAU, L):
    """Máscaras booleanas por límite. X: (n, 4) = [q1, dq1, q2, dq2]; TAU: (n, 2); L: dict (limites.BASE).

    Alinear: X[k+1] es el resultado de aplicar TAU[k] (usar x_hist[1:] y u_hist[:-1]).
    """
    q1, v1, q2, v2 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    return {
        "rod_flexion": q1 < L["q1_min"],
        "rod_hiperext": q1 > L["q1_max"],
        "tob_plantar": q2 < L["q2_min"],
        "tob_dorsi": q2 > L["q2_max"],
        "vel_rod": np.abs(v1) > L["v1"],
        "vel_tob": np.abs(v2) > L["v2"],
        "par_rod": np.abs(TAU[:, 0]) > L["t1"],
        "par_tob": np.abs(TAU[:, 1]) > L["t2"],
    }


def _a_control(m, sub=SUB):
    n = (len(m) // sub) * sub
    return m[:n].reshape(-1, sub).any(axis=1)


def contar(X, TAU, L, sub=SUB, imprimir=True):
    """Devuelve {límite: (subpasos, pasos_de_control)} y 'cualquiera': (subpasos, pasos_de_control)."""
    mk = mascaras(X, TAU, L)
    res = {k: (int(m.sum()), int(_a_control(m, sub).sum())) for k, m in mk.items()}
    cualquiera = np.any(list(mk.values()), axis=0)
    res["cualquiera"] = (int(cualquiera.sum()), int(_a_control(cualquiera, sub).sum()))
    if imprimir:
        total = len(_a_control(cualquiera, sub))
        for k, (s, c) in res.items():
            print(f"{k:13s} subpasos {s:6d}   pasos de control {c:5d}")
        print(f"(pasos de control totales: {total})")
    return res


def instante_pico(TAU, dt=0.001):
    """Instante [s] y valor del pico de |τ| de cada articulación."""
    k = np.abs(TAU).argmax(axis=0)
    return {"rod": (k[0] * dt, TAU[k[0], 0]), "tob": (k[1] * dt, TAU[k[1], 1])}
