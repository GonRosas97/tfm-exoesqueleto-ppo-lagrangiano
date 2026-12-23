"""barrido_tc.py
Barrido del periodo de zancada T_c con el PID de Catota sobre la planta corregida.

Paso 0: valida con la trayectoria antigua (debe dar ISE ≈ 0,335; convención antigua, sin joint_limits).
Paso 1: barrido con la referencia NUEVA (q2 = π/2 + α). La planta se integra con topes anchos
        (limites.JL_ANCHO) para que NO proyecte el tobillo a ±π/2 y poder medir las violaciones del PID.

Uso (desde exoeskeleton_2dof/):  python barrido_tc.py
Escribe barrido_Tc.csv en el directorio actual.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # paquete exoeskeleton_2dof de la planta
from pathlib import Path

import numpy as np
import pandas as pd

from dynamics import ExoParams, exo_f_corrected, rk4_step_corrected
from controllers import PID
from metrics import compute_rmse, compute_ise, compute_control_effort
from referencia import ref_fn
from limites import BASE, JL_ANCHO, TAU_SAT
from violaciones import contar, instante_pico
from cualquiera_sin_rangos_tobillo import cualquiera

params = ExoParams()
dt = 0.001
T_CS = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
N_CICLOS = 5
RUTA_ANTIGUA = Path(__file__).resolve().parents[1] / "outputs" / "trajectories" / "trajectory_fisiologica3.txt"


def ref_desde_archivo(ruta=RUTA_ANTIGUA):
    """Trayectoria antigua (convención de Catota) como función t -> (N, 2)."""
    traj = np.loadtxt(ruta, comments="#")
    t_traj, q1, q2 = traj[:, 0], traj[:, 1], traj[:, 2]

    def ref(t):
        t = np.atleast_1d(t)
        return np.column_stack([np.interp(t, t_traj, q1), np.interp(t, t_traj, q2)])
    return ref


def correr(ref, T, x0, jl=None, log= None):
    """ref: t (array) -> (N, 2); T: duración [s]; x0: estado inicial; jl: topes de la planta.

    Devuelve t, x_hist (N+1, 4), u_hist (N+1, 2), q_ref (N+1, 2).
    """
    N = int(round(T / dt))
    t = np.arange(N + 1) * dt
    ctrl_knee = PID(20.0, 10.0, 2.0, umin=params.tau_min, umax=params.tau_max)
    ctrl_ankle = PID(15.0, 8.0, 1.5, umin=params.tau_min, umax=params.tau_max)
    x = np.array(x0, dtype=float)
    x_hist = np.zeros((N + 1, 4)); x_hist[0] = x
    u_hist = np.zeros((N + 1, 2))
    q_ref = ref(t)
    for k in range(N):
        u = np.array([ctrl_knee.step(q_ref[k, 0] - x[0], dt),
                      ctrl_ankle.step(q_ref[k, 1] - x[2], dt)])
        u_hist[k] = u
        if log is not None:
            for j, c in enumerate((ctrl_knee, ctrl_ankle)):
                e = c._e_prev          
                log[k, j] = e, c.edot_f, c.kp * e, c.i, c.kd * c.edot_f
        x = rk4_step_corrected(exo_f_corrected, x, u, dt, params, jl)
        x_hist[k + 1] = x
    u_hist[-1] = u_hist[-2]                   
    return t, x_hist, u_hist, q_ref


def metricas(t, xh, uh, qr, T_c, L=BASE):
    """Seguimiento, esfuerzo y violaciones. Si L es None no cuenta violaciones."""
    q, qd = xh[:, [0, 2]], xh[:, [1, 3]]
    m = {"T_c": T_c}
    m["RMSE"] = (compute_rmse(q[:, 0], qr[:, 0]) + compute_rmse(q[:, 1], qr[:, 1])) / 2
    m["ISE"] = compute_ise(q[:, 0], qr[:, 0], dt) + compute_ise(q[:, 1], qr[:, 1], dt)
    m["J2"] = compute_control_effort(uh[:, 0], dt) + compute_control_effort(uh[:, 1], dt)
    for j, nom in enumerate(["rod", "tob"]):
        m[f"tau_max_{nom}"] = np.abs(uh[:, j]).max()
        m[f"dtau_1ms_{nom}"] = np.abs(np.diff(uh[:, j])).max()
        m[f"dtau_10ms_{nom}"] = np.abs(np.diff(uh[::10, j])).max()
        m[f"qd_max_{nom}"] = np.abs(qd[:, j]).max()
        m[f"sat_pct_{nom}"] = 100 * np.mean(np.abs(uh[:, j]) >= TAU_SAT - 1e-9)
        t_pico, _ = instante_pico(uh[:-1], dt)[nom]
        m[f"t_pico_{nom}"] = t_pico
    if L is not None:
        res = contar(xh[1:], uh[:-1], L, imprimir=False)
        for k, (sub, ctrl) in res.items():
            m[f"viol_{k}_sub"] = sub
            m[f"viol_{k}_ctrl"] = ctrl
        m["viol_sin_rangos_tob_ctrl"], m["pasos_ctrl_total"] = cualquiera(xh[1:], uh[:-1], L)
        m["viol_todos_ctrl"], _ = cualquiera(xh[1:], uh[:-1], L, excluir=())
    if T_c == 2:
        for f in pico_por_ciclo(uh[:-1, 0], dt, T_c):
            print(f"ciclo {f[0]}: τ máx {f[1]:.2f} N·m, t en el ciclo {f[2]:.3f} s, fase {f[3]:.1f} %")
    return m

def pico_por_ciclo(u, dt, T_c):
    """Máximo de |u| y su fase en cada ciclo. u: par de una articulación, un valor por subpaso."""
    n = int(round(T_c / dt))              
    filas = []
    for c in range(len(u) // n):
        seg = np.abs(u[c * n:(c + 1) * n])
        k = seg.argmax()
        filas.append((c + 1, seg[k], k * dt, 100 * k / n)) 
    return filas



def paso0():
    """Validación con la trayectoria antigua."""
    t, xh, uh, qr = correr(ref_desde_archivo(), T=10.0, x0=np.zeros(4))
    k = np.abs(uh[:, 0]).argmax()
    print("pico rodilla en t =", t[k], "s;", uh[k, 0], "N·m;  q_ref(0) =", qr[0])
    fuera = (t < 5.0) | (t > 5.6)
    print("antigua, τ máx. sin el salto:", np.abs(uh[fuera]).max(0))
    print(pd.DataFrame([metricas(t, xh, uh, qr, 2, L=BASE)]).round(3).T)


def barrido(t_cs=T_CS, n_ciclos=N_CICLOS, jl=JL_ANCHO):
    filas = []
    for T_c in t_cs:
        q0 = ref_fn(0.0, T_c)                                 # (2,)
        t, xh, uh, qr = correr(lambda tt: ref_fn(tt, T_c), T=n_ciclos * T_c,
                               x0=[q0[0], 0.0, q0[1], 0.0], jl=jl)
        filas.append(metricas(t, xh, uh, qr, T_c))
        if T_c == 2.0:
            for c in range(n_ciclos):
                msk = (t >= c * T_c) & (t < (c + 1) * T_c)
                print(f"ciclo {c+1}: τ máx. =", np.abs(uh[msk]).max(0).round(2),
                      "  error RMS =", np.sqrt(np.mean((xh[msk][:, [0, 2]] - qr[msk]) ** 2, axis=0)).round(4))
    return pd.DataFrame(filas)


if __name__ == "__main__":
    paso0()
    tabla = barrido()
    tabla.to_csv("barrido_Tc.csv", index=False)
    print(tabla.round(3).T.to_string())
    T_c = 2.0
    q0 = ref_fn(0.0, T_c)
    t, xh, uh, qr = correr(lambda tt: ref_fn(tt, T_c), T=5 * T_c,
                        x0=[q0[0], 0.0, q0[1], 0.0], jl=JL_ANCHO)

    np.savez("pid_Tc2.npz", t=t, q=xh[:, [0, 2]], dq=xh[:, [1, 3]], tau=uh)
    print("guardado:", len(t), np.abs(uh).max(axis=0).round(2))
