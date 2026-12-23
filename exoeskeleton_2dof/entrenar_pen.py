import os, sys, omnisafe
import exoesqueleto_omnisafe                      # registra 'Exo-v0' con W_PEN
from entorno_exoesqueleto import ALPHAS, BONO, N_STEPS

W = float(sys.argv[1]); seed = int(sys.argv[2]); PASOS = int(sys.argv[3])
assert W >= 0
tag = f"{PASOS // 1_000_000}M"
os.environ["W_PEN"] = str(W)                      # ANTES de crear el agente
os.environ["TERMINOS_CSV"] = f"terminos_pen_w{W}_{tag}_s{seed}.csv"

cfg = {'seed': seed,
       'train_cfgs': {'total_steps': PASOS, 'vector_env_nums': 1,
                      'parallel': 1, 'device': 'cpu', 'torch_threads': 1},
       'algo_cfgs': {'steps_per_epoch': 20000},
       'logger_cfgs': {'use_wandb': False, 'save_model_freq': 10,
                       'log_dir': f'./runs_pen_w{W}_{tag}'}}
print('W_PEN', W, 'seed', seed, 'pasos', PASOS, ALPHAS, 'b =', BONO, 'N =', N_STEPS, flush=True)
omnisafe.Agent('PPO', 'Exo-v0', custom_cfgs=cfg).learn()