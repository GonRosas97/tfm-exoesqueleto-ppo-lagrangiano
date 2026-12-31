"""Analisis del tobillo (sin reentrenar): PID y politicas finales en los mismos episodios que evaluar.py.

Ejecutar desde la carpeta de las corridas:
    python extraer_rollouts.py              (PID + PPO-Lagrangiano y PPO, semillas 30-34)
    python extraer_rollouts.py --solo-pid   (comprobacion rapida)

Salidas: tobillo.txt, rollouts.npz, fig_tobillo.png
"""
import glob, json, os, re, sys, types
from pathlib import Path
import numpy as np
from controllers import PID
from entorno_exoesqueleto import entorno_exoesqueleto_env, ref, ALPHAS
from limites import BASE, TAU_ESCALA

SCOPE_ACTUAL = Path(__file__).resolve().parent
sys.path.insert(0, str(SCOPE_ACTUAL))
paquete = types.ModuleType("exoeskeleton_2dof")
paquete.__path__ = [str(SCOPE_ACTUAL)]
sys.modules.setdefault("exoeskeleton_2dof", paquete)

CICLO = 200                       
EPISODIOS = 30
SEMILLAS = (30, 31, 32, 33, 34)
CARPETAS = {"PPO-Lagrangiano": "runs_final_d15/PPOLag-*/SCOPE_ACTUALseed-{s:03d}-*",
            "PPO penalizacion fija": "runs_pen_w3.16_3M/PPO-*/seed-{s:03d}-*"}


def politica(run):
    """Devuelve la funcion obs -> accion de una corrida (igual que evaluar.py)."""
    import torch
    from omnisafe.common import Normalizer
    from omnisafe.models.actor import ActorBuilder
    cfg = json.load(open(os.path.join(run, "config.json")))
    pt = max(glob.glob(os.path.join(run, "torch_save", "epoch-*.pt")),
             key=lambda p: int(re.search(r"epoch-(\d+)\.pt$", p).group(1)))
    datos = torch.load(pt, weights_only=False)
    print("modelo:", pt, flush=True)
    env = entorno_exoesqueleto_env()
    m = cfg["model_cfgs"]
    actor = ActorBuilder(env.observation_space, env.action_space, m["actor"]["hidden_sizes"],
                         m["actor"]["activation"], m["weight_initialization_mode"]).build_actor(m["actor_type"])
    actor.load_state_dict(datos["pi"])
    actor.eval()
    norm = None
    if "obs_normalizer" in datos:
        norm = Normalizer(env.observation_space.shape, clip=5)
        norm.load_state_dict(datos["obs_normalizer"])

    def nuevo_episodio(env):
        def accion(obs):
            with torch.no_grad():
                o = torch.as_tensor(obs, dtype=torch.float32)
                if norm is not None:
                    o = norm.normalize(o)
                return actor.predict(o, deterministic=True).numpy()
        return accion
    return nuevo_episodio


def pid(env):
    pr = PID(20., 10., 2., umin=-30., umax=30.)
    pt = PID(15., 8., 1.5, umin=-5., umax=5.)

    def accion(obs):
        qd = ref(env.t)[0]
        u = np.array([pr.step(qd[0] - env.x[0], 0.01), pt.step(qd[1] - env.x[2], 0.01)])
        return u / TAU_ESCALA
    return accion


def correr(fabrica):
    env = entorno_exoesqueleto_env()
    Q, QR, TAU, primero = [], [], [], None
    for ep in range(EPISODIOS):
        obs, _ = env.reset(seed=1000 + ep)
        accion = fabrica(env)
        tray, fin = [], False
        while not fin:
            obs, _, term, trunc, _ = env.step(accion(obs))
            q, qr, tau = env.x[0::2].copy(), ref(env.t)[0].copy(), env.tau_prev.copy()
            tray.append((q, qr, tau))
            if env.n_paso > 0:   # los 3 ciclos
                Q.append(q); QR.append(qr); TAU.append(tau)
            fin = term or trunc
        if ep == 0:
            primero = [np.array(v) for v in zip(*tray)]
    return np.array(Q), np.array(QR), np.array(TAU), primero


def metricas(Q, QR, TAU):
    e = Q - QR
    norma = np.linalg.norm(e, axis=1)
    parte = e ** 2 / np.maximum(norma, 1e-12)[:, None]      # parte[:,0] + parte[:,1] = ||e||
    return dict(
        rmse=np.sqrt(np.mean(e ** 2, axis=0)),
        termino=ALPHAS["alfa1"] * norma.mean(),
        aporte=ALPHAS["alfa1"] * parte.mean(axis=0),
        sin_error_tob=ALPHAS["alfa1"] * np.abs(e[:, 0]).mean(),
        tau_rms=np.sqrt(np.mean(TAU ** 2, axis=0)),
        tau_max=np.abs(TAU).max(axis=0),
        rango_q=Q.max(axis=0) - Q.min(axis=0))


def linea(nombre, m):
    pct = 100 * m["aporte"] / m["aporte"].sum()
    return "\t".join([nombre,
        f"{m['rmse'][0]:.4f}", f"{m['rmse'][1]:.4f}", f"{m['termino']:.4f}",
        f"{m['aporte'][0]:.4f}", f"{m['aporte'][1]:.4f}", f"{pct[1]:.1f}",
        f"{m['sin_error_tob']:.4f}", f"{m['tau_rms'][1]:.3f}", f"{m['tau_max'][1]:.3f}",
        f"{m['rango_q'][1]:.3f}"])


def main():
    solo_pid = "--solo-pid" in sys.argv
    texto = ["\t".join(["control", "RMSE_rod", "RMSE_tob", "termino_error", "aporte_rod", "aporte_tob",
                        "aporte_tob_%", "termino_si_tob_perfecto", "par_tob_RMS", "par_tob_max", "rango_q_tob"])]
    Q, QR, TAU, pid0 = correr(pid)
    texto.append(linea("PID", metricas(Q, QR, TAU)))
    print(texto[-1], flush=True)
    quieto = np.sqrt(np.mean((QR - QR.mean(axis=0)) ** 2, axis=0))
    rango = QR.max(axis=0) - QR.min(axis=0)
    nota = [f"Referencia (3 ciclos): rango rodilla {rango[0]:.3f} rad, tobillo {rango[1]:.3f} rad",
            f"RMSE de una articulacion inmovil en el angulo medio de la referencia: rodilla {quieto[0]:.4f}, tobillo {quieto[1]:.4f} rad",
            f"Limite de seguridad de par del tobillo: {BASE['t2']} N·m; escala de accion: {TAU_ESCALA[1]} N·m"]

    resultados = {}
    if not solo_pid:
        for alg, patron in CARPETAS.items():
            resultados[alg] = []
            for s in SEMILLAS:
                hits = glob.glob(patron.format(s=s))
                assert len(hits) == 1, f"{patron.format(s=s)}: {len(hits)} carpetas {hits}"
                Q, QR2, TAU, primero = correr(politica(hits[0]))
                m = metricas(Q, QR2, TAU)
                resultados[alg].append((s, m, primero))
                texto.append(linea(f"{alg} s{s}", m))
                print(texto[-1], flush=True)

    with open("tobillo.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(texto + [""] + nota) + "\n")
    print("\n".join([""] + nota))
    if solo_pid:
        return

    # Semilla representativa: la de RMSE de tobillo mediano entre las 5
    rep = {alg: sorted(r, key=lambda x: x[1]["rmse"][1])[2] for alg, r in resultados.items()}
    lag, ppo = resultados["PPO-Lagrangiano"], resultados["PPO penalizacion fija"]
    t = np.arange(1, len(pid0[0]) + 1) * 0.01
    np.savez("rollouts.npz", t=t, q_ref=pid0[1], q_pid=pid0[0], tau_pid=pid0[2],
             q_lag=np.array([p[0] for _, _, p in lag]), tau_lag=np.array([p[2] for _, _, p in lag]),
             q_ppo=np.array([p[0] for _, _, p in ppo]), tau_ppo=np.array([p[2] for _, _, p in ppo]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ciclo = slice(0, 3 * CICLO)  
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.8), sharex=True)
    series = [("PID", pid0, "0.35", "--")]
    for alg, nom, color in (("PPO-Lagrangiano", "PPO-Lagrangiano", "#1f77b4"),
                            ("PPO penalizacion fija", "PPO con penalización fija", "#d62728")):
        s, _, p = rep[alg]
        series.append((f"{nom} (semilla {s})", p, color, "-"))
    ax[0].plot(t[ciclo], pid0[1][ciclo, 1], color="k", lw=2, label="Referencia")
    for nom, p, color, ls in series:
        ax[0].plot(t[ciclo], p[0][ciclo, 1], color=color, ls=ls, lw=1.4, label=nom)
        ax[1].plot(t[ciclo], p[2][ciclo, 1], color=color, ls=ls, lw=1.4)
    for signo in (-1, 1):
        ax[1].axhline(signo * BASE["t2"], color="k", ls=":", lw=1)
    ax[0].set_ylabel("Ángulo del tobillo (rad)")
    ax[1].set_ylabel("Par del tobillo (N·m)")
    ax[1].set_xlabel("t (s)")
    ax[0].set_title("(a)", loc="left", fontsize=10)
    ax[1].set_title("(b) Líneas punteadas: límite de seguridad de par", loc="left", fontsize=10)
    for a in ax:
        a.grid(alpha=0.3)
    fig.legend(ncol=2, fontsize=8, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig("fig_tobillo.png", dpi=250)
    print("Guardados tobillo.txt, rollouts.npz y fig_tobillo.png")


if __name__ == "__main__":
    main()
