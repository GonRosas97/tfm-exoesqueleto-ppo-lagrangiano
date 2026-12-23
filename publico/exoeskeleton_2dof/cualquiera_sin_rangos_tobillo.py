"""
Archivo utlizado para contar el número de violaciones registrados en el tobillo
"""
import numpy as np
from violaciones import mascaras, _a_control, SUB

def cualquiera(X, TAU, L, excluir=("tob_plantar", "tob_dorsi")):
    mk = mascaras(X, TAU, L)
    m = np.any([v for k, v in mk.items() if k not in excluir], axis=0)
    return int(_a_control(m, SUB).sum()), len(_a_control(m, SUB))
