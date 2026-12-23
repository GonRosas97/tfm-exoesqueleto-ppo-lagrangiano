import numpy as np
import gymnasium as gym

from gymnasium import spaces
from referencia import ref_completa
from limites import BASE,JL_TOPE,TAU_ESCALA
from dynamics import rk4_step_corrected, exo_f_corrected, ExoParams

DT_SUB = 0.001          # subpaso de integración (RK4, planta corregida)
DT_CTRL = 0.010          # paso de control
N_SUB = 10             # subpasos por paso de control
T_C = 2.0            # duración del ciclo
N_STEPS = 600            # pasos por episodio (= 3 ciclos)
ESCALA  = TAU_ESCALA     # N·m: rodilla, tobillo (escala de acción y τ_máx)
LIM  = BASE           # seguridad (generan costo): 8 límites por articulación

ALPHAS = dict(
    alfa1=1,  
    alfa2=0.36, 
    alfa3=37, 
)
BONO = 1
def ref(t):                          
    q, dq, _ = ref_completa(t, T_C)
    return q[0], dq[0]

import os
ALPHAS["alfa3"] = float(os.environ.get("ALFA3", 37.0))

class entorno_exoesqueleto_env(gym.Env):

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (14,), np.float32)

        self.p = ExoParams()
        self.n_paso = 0
        self.t = 0.0
        self.tau_prev = np.zeros(2)




    def obs(self, q, dq, t, tau_prev):
        phi = 2*np.pi*t / T_C
        q_d, dq_d = ref(t)
        q_next = ref(t + DT_CTRL)[0]
        return np.concatenate([q, dq, q - q_d, dq - dq_d, q_next,
                            [np.sin(phi), np.cos(phi)], tau_prev/ESCALA],
                            dtype=np.float32)

    def supera_tope(self, q):                      # q = [q1, q2]
        if q[0] <= JL_TOPE[0][0] or q[0] >= JL_TOPE[0][1]:   # rodilla
            return True
        if q[1] <= JL_TOPE[1][0] or q[1] >= JL_TOPE[1][1]:   # tobillo
            return True
        return False

    def viola(self,lim,q,dq,tau):
        if lim == "q1_min" :
            return q[0]  < BASE[lim]
        elif lim == "q1_max" :
            return q[0] > BASE[lim]
        elif lim == "q2_min" :
            return q[1] < BASE[lim]
        elif lim == "q2_max" :
            return q[1] > BASE[lim]
        elif lim == "v1" :
            return np.abs(dq[0]) > BASE[lim]
        elif lim == "v2" :
            return np.abs(dq[1]) > BASE[lim]
        elif lim == "t1" :
            return np.abs(tau[0]) > BASE[lim]
        elif lim == "t2":
            return np.abs(tau[1]) > BASE[lim]
        return False


    def reset(self,seed=None,options=None):
        super().reset(seed=seed)
        self.t = 0.0
        self.n_paso = 0
        self.tau_prev = np.zeros(2)
        q, dq = ref(0.0)
        q = q + self.np_random.uniform(-0.02, 0.02, size=2)
        self.x = np.array([q[0], dq[0], q[1], dq[1]])
        return self.obs(q, dq, self.t, self.tau_prev), {}

    def step(self,a):                                 # a ∈ [-1, 1]^2
        tau = np.clip(a,-1,1)* ESCALA                                                                                                                                                           # par aplicado (no se recorta más)
        violo = {k: False for k in LIM}          # una bandera por límite
        terminated = False
        for _ in range(N_SUB):
            self.x= rk4_step_corrected(exo_f_corrected,self.x, tau, DT_SUB,self.p ,joint_limits=JL_TOPE)
            q = self.x[0::2]
            dq = self.x[1::2]
            for k in LIM:                        # se revisa en CADA subpaso de 1 ms
                violo[k] |= self.viola(k, q, dq, tau)
            if self.supera_tope(q):                   # anatómico / planta
                terminated = True;
                break
        costo = 1.0 if any(violo.values()) else 0.0       # costo único 0/1 por paso
        self.n_paso += 1
        self.t = self.n_paso * DT_CTRL
        costo_alg = costo + (N_STEPS - self.n_paso if terminated else 0)
        q_d, _ = ref(self.t)
        e = q - q_d
        norm_e = np.linalg.norm(e)
        sum_par =  sum((tau / ESCALA)**2)
        sum_var_par = sum(((tau - self.tau_prev) / ESCALA)**2)
        r = BONO - ALPHAS["alfa1"]*norm_e - ALPHAS["alfa2"]*sum_par - ALPHAS["alfa3"]*sum_var_par
        self.tau_prev = tau
        truncated = self.n_paso >= N_STEPS
        info = {"cost": float(costo_alg), "cost_real": costo,
            "cost_por_limite": violo, "terminos":  np.array([norm_e,sum_par,sum_var_par])}
        return self.obs(q, dq, self.t, self.tau_prev), float(r), terminated, truncated, info
