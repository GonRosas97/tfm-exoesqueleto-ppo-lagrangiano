import os, sys, omnisafe
import exoesqueleto_omnisafe, ev_log

seed = int(sys.argv[1])
PASOS = 900000
os.environ["W_PEN"] = "0"
os.environ["TERMINOS_CSV"] = f"terminos_viablag_s{seed}.csv"
os.environ["EV_CSV"] = f"ev_viablag_s{seed}.csv"
cfg = {'seed': seed,
       'train_cfgs': {'total_steps': PASOS, 'vector_env_nums': 1,
                      'parallel': 1, 'device': 'cpu', 'torch_threads': 1},
       'algo_cfgs': {'steps_per_epoch': 20000},
       'lagrange_cfgs': {'cost_limit': 15.0},
       'logger_cfgs': {'use_wandb': False, 'save_model_freq': 10,
                       'log_dir': './runs_viablag'}}
omnisafe.Agent('PPOLag', 'Exo-v0', custom_cfgs=cfg).learn()
