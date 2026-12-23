"""referencia.py
Referencia de marcha en COORDENADAS DE LA PLANTA (dynamics.py).

ÚNICO lugar donde se convierte Fukuchi → planta:
    rodilla  q1 = −θ            (θ = flexión, positiva en Fukuchi)
    tobillo  q2 = π/2 + α       (α = dorsiflexión positiva en Fukuchi; q2 = 0 = pie alineado con la pierna)
Las derivadas no llevan el π/2: dq1 = −dθ, dq2 = dα.

Unidades de salida: rad, rad/s, rad/s². Formas (N, 2) = [rodilla, tobillo].
Requiere coeficientes_fourier.json junto a este archivo (lo genera ajuste_coeficientes.py).
"""
import json
from pathlib import Path

import numpy as np

from fourier import fourier_derivadas

with open(Path(__file__).with_name("coeficientes_fourier.json"), encoding="utf-8") as f:
    _c = json.load(f)["T05"]            # banda a velocidad cómoda, pierna izquierda
COEFS_RODILLA, COEFS_TOBILLO = _c["Rodilla"], _c["Tobillo"]

DESFASE_TOBILLO = np.pi / 2


def ref_completa(t, T_c=2.0, cR=None, cT=None):
    """q, dq, ddq [rad] de la referencia en coordenadas de la planta; cada una (N, 2).

    t puede ser escalar o array. cR/cT permiten usar los coeficientes de un sujeto.
    """
    cR = COEFS_RODILLA if cR is None else cR
    cT = COEFS_TOBILLO if cT is None else cT
    t = np.atleast_1d(np.asarray(t, dtype=float))
    w = 2 * np.pi / T_c
    qr, dqr, ddqr, _ = fourier_derivadas(w * t, w, cR)
    qt, dqt, ddqt, _ = fourier_derivadas(w * t, w, cT)
    d = np.deg2rad
    q = np.column_stack([-d(qr), DESFASE_TOBILLO + d(qt)])
    dq = np.column_stack([-d(dqr), d(dqt)])
    ddq = np.column_stack([-d(ddqr), d(ddqt)])
    return q, dq, ddq


def ref_fn(t, T_c=2.0):
    """Solo posición. t escalar → vector (2,); t array → (N, 2)."""
    q = ref_completa(t, T_c)[0]
    return q[0] if np.ndim(t) == 0 else q
