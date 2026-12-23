"""limites.py
Límites del problema en coordenadas de la planta (q1 = rodilla, q2 = tobillo con q2 = π/2 + α).
Un solo sitio para que el barrido, el contador de violaciones y el entorno usen los mismos números.
"""
import numpy as np

# Límites de seguridad (los que generan costo). Rangos en rad, velocidades en rad/s,
# pares en N·m.
BASE = dict(
    q1_min=-1.219,   # rodilla: flexión máx.
    q1_max=0.131,   # rodilla: hiperextensión
    q2_min=1.177,   # tobillo: flexión plantar
    q2_max=1.903,   # tobillo: dorsiflexión
    v1=4.445, v2=2.952,
    t1=14.637, t2=2.564,
)

#Límites, terminan el episodio
JL_TOPE = [[-np.pi/2, 0.297],
           [ 0.000,   2.409]]  

# Valores iniciales de partida (no vigentes)
INICIALES = dict(
    q1_min=-1.6, q1_max=0.2,
    q2_min=np.pi / 2 - 0.6, q2_max=np.pi / 2 + 0.4,
    v1=5.0, v2=5.0,
    t1=20.0, t2=20.0,
)


# Topes MUY ANCHOS solo para MEDIR al PID sin que la planta lo proyecte (joint_limits de
# rk4_step_corrected). No son los límites de seguridad ni el tope físico final del entorno.
JL_ANCHO = [[-np.pi / 2, np.pi / 2], [-0.1, np.pi]]

TAU_SAT = 30.0   # saturación física del actuador (ExoParams.tau_max)
TAU_ESCALA = np.array([30.0, 5.0])      # escala de acción del entorno: rodilla, tobillo

