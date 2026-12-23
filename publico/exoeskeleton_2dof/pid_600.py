
"""
Archivo dedica a evaluar el controlador PID en el entorno virtual
"""
import sys
import numpy as np

from pathlib import Path
from controllers import PID   # misma clase PID de la planta
from entorno_exoesqueleto import entorno_exoesqueleto_env, ref
from metricas_extra import Extra

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
env = entorno_exoesqueleto_env()
errores, dtaus, pasos, largos, topes, por = [], [], [], [], 0, {}
CICLO = 200
terminos, costo_total = [], 0.0
ex = Extra()

for ep in range(30):
    env.reset(seed=1000 + ep)
    ex.inicio()
    pr = PID(20., 10., 2., umin=-30., umax=30.); pt = PID(15., 8., 1.5, umin=-5., umax=5.)
    tau_ant, fin, c = None, False, 0

    while not fin:
        qd = ref(env.t)[0]
        u = np.array([pr.step(qd[0] - env.x[0], 0.01), pt.step(qd[1] - env.x[2], 0.01)])
        _, r, term, trunc, info = env.step(u / np.array([30., 5.]))
        tau = env.tau_prev.copy()
        costo_total += info["cost_real"]
        ex.paso(env.x[0::2] - ref(env.t)[0], tau, info["cost_real"], env.n_paso > CICLO)

        if env.n_paso > CICLO:
            errores.append(env.x[0::2] - ref(env.t)[0])
            terminos.append(info["terminos"])
            if tau_ant is not None: dtaus.append(np.abs(tau - tau_ant))
            c += info["cost_real"]
            for k, v in info["cost_por_limite"].items(): por[k] = por.get(k, 0) + int(v)

        tau_ant = tau
        fin = term or trunc
    ex.fin(term)
    pasos.append(c); largos.append(env.n_paso); topes += int(term)

errores, dtaus = np.array(errores), np.array(dtaus); N = len(errores)
rm = np.sqrt(np.mean(errores**2, axis=0))

print(f"episodios: 30  pasos medios: {np.mean(largos):.1f}  terminados por tope: {topes}")
print("RMSE [rad] rodilla, tobillo:", rm.round(4), " [°]:", np.degrees(rm).round(2))
print("|dtau| p95 [N·m]:", np.percentile(dtaus, 95, axis=0).round(3), " máx:", dtaus.max(axis=0).round(3))
print(f"pasos con coste: {100*sum(pasos)/N:.1f} %  | por episodio: media {np.mean(pasos):.1f}, mín {min(pasos):.0f}, máx {max(pasos):.0f}")
print("por límite (%):", {k: round(100*v/N, 1) for k, v in por.items()})

pen = np.mean(terminos, axis=0) * np.array([1, 0.36, 37])

print("penalización [error, par, suav]:", pen.round(4))
print("reparto (%):", (100*pen/pen.sum()).round(1))
print("pasos con coste por episodio (600):", costo_total/30)

ex.imprimir()
