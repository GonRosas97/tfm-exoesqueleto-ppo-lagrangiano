import sys, omnisafe
import exoesqueleto_omnisafe                      # registra 'Exo-v0'
import os
from entorno_exoesqueleto import ALPHAS, BONO, N_STEPS
D, PASOS = 15.0,1000000 #15.0, 1_000_000

seed = int(sys.argv[1])
os.environ["TERMINOS_CSV"] = f"terminos_d15_s{seed}.csv" 

cfg = {'seed': seed,
       'train_cfgs': {'total_steps': PASOS, 'vector_env_nums': 1,
                      'parallel': 1, 'device': 'cpu', 'torch_threads': 1},
       'algo_cfgs': {'steps_per_epoch': 20000},
       'lagrange_cfgs': {'cost_limit': D},
       'logger_cfgs': {'use_wandb': False, 'save_model_freq': 10,
                       'log_dir': './runs_d15'}}
print('seed', seed, 'd', D, 'pasos', PASOS, ALPHAS, 'b =', BONO, 'N =',N_STEPS,flush=True)
omnisafe.Agent('PPOLag', 'Exo-v0', custom_cfgs=cfg).learn()