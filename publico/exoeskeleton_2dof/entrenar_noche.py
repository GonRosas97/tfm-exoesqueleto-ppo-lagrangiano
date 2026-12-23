import os, sys, omnisafe
import exoesqueleto_omnisafe                      # registra 'Exo-v0'
from entorno_exoesqueleto import ALPHAS, BONO, N_STEPS

seed, PASOS = int(sys.argv[1]), int(sys.argv[2])
d = int(sys.argv[3]) if len(sys.argv) > 3 else 15
D = float(d)
tag = f"{PASOS // 1_000_000}M"
os.environ["TERMINOS_CSV"] = f"terminos_d{D}_{tag}_s{seed}.csv"
assert "W_PEN" not in os.environ
cfg = {'seed': seed,
       'train_cfgs': {'total_steps': PASOS, 'vector_env_nums': 1,
                      'parallel': 1, 'device': 'cpu', 'torch_threads': 1},
       'algo_cfgs': {'steps_per_epoch': 20000},
       'lagrange_cfgs': {'cost_limit': D},
       'logger_cfgs': {'use_wandb': False, 'save_model_freq': 10,
                       'log_dir': f'./runs_final_d{d}'}}
print('seed', seed, 'd', D, 'pasos', PASOS, ALPHAS, 'b =', BONO, 'N =', N_STEPS, flush=True)
omnisafe.Agent('PPOLag', 'Exo-v0', custom_cfgs=cfg).learn()
