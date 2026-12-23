"""
Archivo utilizado para comprobar el entorno virtual mediante el método check_env.
Evalua el ambiente durante 5 episodios, no entrenda ningún algoritmo
"""
import time
from gymnasium.utils.env_checker import check_env
from entorno_exoesqueleto import entorno_exoesqueleto_env
import numpy as np

env = entorno_exoesqueleto_env()
check_env(env, skip_render_check=True)
print("check_env OK")

env.action_space.seed(0)
for ep in range(5):
    env.reset(seed=ep)
    pasos, costo, terminos = 0, 0.0, []
    terminated = truncated = False
    inicio = time.perf_counter()
    R = 0
    while not (terminated or truncated):
        _, r, terminated, truncated, info = env.step(env.action_space.sample())
        pasos += 1
        costo += info["cost"]
        terminos.append(info["terminos"])
        R += r
    seg = time.perf_counter() - inicio
    print(f"ep {ep}: pasos={pasos} costo={costo:.0f} tope={terminated}  recompensa={R}"
          f"[e, a2, da2]={np.mean(terminos, axis=0).round(3)} "
          f"ms/paso={1000*seg/pasos:.2f}")