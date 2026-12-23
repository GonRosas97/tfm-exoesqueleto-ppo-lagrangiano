import os, sys, omnisafe
import exoesqueleto_omnisafe, ev_log
from entorno_exoesqueleto import entorno_exoesqueleto_env

W = 3.16
_step = entorno_exoesqueleto_env.step
def step(self, a):            # penaliza SOLO la terminación (600 - n)
    obs, r, term, trunc, info = _step(self, a)
    r -= W * (info["cost"] - info["cost_real"])
    return obs, r, term, trunc, info
entorno_exoesqueleto_env.step = step

seed = int(sys.argv[1])
PASOS = int(sys.argv[2]) if len(sys.argv) > 2 else 900000
os.environ["W_PEN"] = "0"
os.environ["TERMINOS_CSV"] = f"terminos_viabterm_{PASOS}_s{seed}.csv"
os.environ["EV_CSV"] = f"ev_viabterm_{PASOS}_s{seed}.csv"
cfg = {'seed': seed,
       'train_cfgs': {'total_steps': PASOS, 'vector_env_nums': 1,
                      'parallel': 1, 'device': 'cpu', 'torch_threads': 1},
       'algo_cfgs': {'steps_per_epoch': 20000},
       'logger_cfgs': {'use_wandb': False, 'save_model_freq': 10,
                       'log_dir': f'./runs_viabterm_{PASOS}'}}
omnisafe.Agent('PPO', 'Exo-v0', custom_cfgs=cfg).learn()
