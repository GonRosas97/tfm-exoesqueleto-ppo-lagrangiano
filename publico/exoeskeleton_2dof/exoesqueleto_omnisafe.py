import torch
from omnisafe.envs.core import CMDP, env_register
from entorno_exoesqueleto import entorno_exoesqueleto_env,N_STEPS

import os, csv
import numpy as np

@env_register
class ExoCMDP(CMDP):
    _support_envs = ['Exo-v0']
    need_auto_reset_wrapper = True      # reinicia al acabar el episodio
    need_time_limit_wrapper = False     # el entorno ya trunca en 600

    def __init__(self, env_id, num_envs=1, device='cpu', **kwargs):
        assert num_envs == 1
        self._num_envs = 1
        self._device = torch.device(device)
        self._env = entorno_exoesqueleto_env()
        self._observation_space = self._env.observation_space
        self._action_space = self._env.action_space
        self._csv = os.environ.get("TERMINOS_CSV", "terminos.csv")
        self._W_PEN = float(os.environ.get("W_PEN", 0))
        print("ExoCMDP W_PEN =", self._W_PEN, flush=True)
        self._acum()

    def _t(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self._device)

    def reset(self, seed=None, options=None):
        obs, info = self._env.reset(seed=seed, options=options)
        self._acum()
        return self._t(obs), info

    def step(self, action):
        a = action.detach().cpu().numpy()
        obs, r, terminated, truncated, info = self._env.step(a)
        self._sum += info["terminos"]; 
        self._n += 1
        self._creal += info["cost_real"]
        if self._W_PEN > 0:
            r = r - self._W_PEN * info["cost"]
        if terminated or truncated:
            with open(self._csv, "a", newline="") as f:
                # pasos, tope, coste real, e, a2, da2
                csv.writer(f).writerow([self._n, int(terminated), self._creal,
                                        *(self._sum / self._n)])
            self._acum()
        return (self._t(obs), self._t(r), self._t(info["cost"]),
                torch.as_tensor(terminated), torch.as_tensor(truncated), {})

    def _acum(self):
        self._sum = np.zeros(3); 
        self._n = 0; 
        self._creal = 0.0

    @property
    def max_episode_steps(self):
        return N_STEPS

    def set_seed(self, seed):
        self._env.reset(seed=seed)

    def render(self):
        return None

    def close(self):
        self._env.close()