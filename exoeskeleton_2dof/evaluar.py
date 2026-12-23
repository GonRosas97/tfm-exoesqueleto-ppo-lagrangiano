import glob, json, os, re, sys         
import numpy as np
import torch
from omnisafe.common import Normalizer
from omnisafe.models.actor import ActorBuilder
from entorno_exoesqueleto import entorno_exoesqueleto_env, ref
from metricas_extra import Extra
from limites import JL_TOPE


if len(sys.argv) > 1:
    run = sys.argv[1]
else:
    run = os.path.dirname(max(glob.glob('runs/**/progress.csv', recursive=True),
                              key=os.path.getmtime))
cfg = json.load(open(os.path.join(run, 'config.json')))
pt = max(glob.glob(os.path.join(run, 'torch_save', 'epoch-*.pt')),
         key=lambda p: int(re.search(r'epoch-(\d+)\.pt$', p).group(1)))
datos = torch.load(pt, weights_only=False)
print('modelo:', pt)

env = entorno_exoesqueleto_env()
m = cfg['model_cfgs']
actor = ActorBuilder(env.observation_space, env.action_space,
                     m['actor']['hidden_sizes'], m['actor']['activation'],
                     m['weight_initialization_mode']).build_actor(m['actor_type'])
actor.load_state_dict(datos['pi'])
actor.eval()

norm = None
if 'obs_normalizer' in datos:
    norm = Normalizer(env.observation_space.shape, clip=5)
    norm.load_state_dict(datos['obs_normalizer'])

errores, dtaus, costos, largos, topes, por_limite = [], [], 0.0, [], 0, {}

resumen = {}
TOL = 1e-5

def registrar_tope(q, ep, n_step):      # q = [q1, q2]
    casos = {
        "q1_min": q[0] <= JL_TOPE[0][0] + TOL,
        "q1_max": q[0] >= JL_TOPE[0][1] - TOL,
        "q2_min": q[1] <= JL_TOPE[1][0] + TOL,
        "q2_max": q[1] >= JL_TOPE[1][1] - TOL,
    }
    tocados = [k for k, v in casos.items() if v]
    resumen[ep] = {"topes": tocados, "q": q.tolist(), "pasos": n_step}

CICLO = 200                 # pasos del primer ciclo, se descartan
terminos = []
costo_total = 0.0           # los 600 pasos, para comparar con d

ex = Extra()
for ep in range(30):
    obs, _ = env.reset(seed=1000 + ep)
    ex.inicio()
    tau_ant, fin = None, False
    n_step = 0
    while not fin:
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32)
            if norm is not None:
                o = norm.normalize(o)
            a = actor.predict(o, deterministic=True).numpy()   # sin ruido
        obs, r, term, trunc, info = env.step(a)
        # Detectar q cuanod se termina el episodio
        n_step += 1
        if term: 
            registrar_tope(obs[:2], ep, n_step)
        tau = env.tau_prev.copy()
        costo_total += info['cost_real']
        ex.paso(env.x[0::2] - ref(env.t)[0], tau, info["cost_real"], env.n_paso > CICLO)
        if env.n_paso > CICLO:
            errores.append(env.x[0::2] - ref(env.t)[0])
            terminos.append(info['terminos'])
            if tau_ant is not None:
                dtaus.append(np.abs(tau - tau_ant))
            costos += info['cost_real']
            for k, v in info['cost_por_limite'].items():
                por_limite[k] = por_limite.get(k, 0) + int(v)
        tau_ant = tau
        fin = term or trunc
    ex.fin(term)
    largos.append(env.n_paso)
    topes += int(term)

errores, dtaus = np.array(errores), np.array(dtaus)
N = len(errores)
print(f'episodios: 30  pasos medios: {np.mean(largos):.1f}  terminados por tope: {topes}')
if N > 0 and len(dtaus) > 0:
    rmse = np.sqrt(np.mean(errores**2, axis=0))
    print('RMSE [rad] rodilla, tobillo:', rmse.round(4), ' [°]:', np.degrees(rmse).round(2))
    print('|dtau| p95 [N·m]:', np.percentile(dtaus, 95, axis=0).round(3),
          ' máx:', dtaus.max(axis=0).round(3))
    print(f'pasos con coste: {100*costos/N:.1f} %')
    print('por límite (%):', {k: round(100*v/N, 1) for k, v in por_limite.items()})
else:
    print(f"Sin pasos en los ciclos 2 y 3 (los episodios terminan antes del paso',{CICLO}, '): no se calculan RMSE, Δτ ni coste en esos ciclos")

counters = {}
for ep,val in resumen.items():
    print(f"episodio {ep} resultado {val}")
    for tope in val["topes"]:
        if tope not in counters:
            counters[tope] = 1
        else:
            counters[tope] += 1
print(counters)
if terminos:
    pen = np.mean(terminos, axis=0) * np.array([1, 0.36, 37])
    print('penalización [error, par, suav]:', pen.round(4))
    print('reparto (%):', (100*pen/pen.sum()).round(1))
print('pasos con coste por episodio (600):', costo_total/30)
print('topes:', counters)
ex.imprimir()
