"""fourier.py
Serie de Fourier truncada: ajuste por mínimos cuadrados, evaluación y derivadas analíticas.
"""
import numpy as np


def ajustar_fourier(q, N, lam=0.0):
    """Ajusta N armónicos a una curva del ciclo de marcha (0 a 100 %, 101 puntos).

    lam : peso de la regularización del jerk (0 = ajuste normal).
    Devuelve a0, an, bn.
    """
    q = np.asarray(q, dtype=float)[:-1]          # el 100 % repite al 0 %
    M = len(q)
    phi = 2 * np.pi * np.arange(M) / M
    k = np.arange(1, N + 1)

    # Matriz de diseño: [1, cos(kφ)..., sin(kφ)...]
    A = np.hstack([np.ones((M, 1)),
                   np.cos(np.outer(phi, k)),
                   np.sin(np.outer(phi, k))])

    # Regularización del jerk: penaliza k^6 (a0 no se penaliza)
    pesos = np.concatenate([[0], k**6, k**6]).astype(float)
    c = np.linalg.solve(A.T @ A + lam * np.diag(pesos), A.T @ q)
    return c[0], c[1:N + 1], c[N + 1:]


def fourier(phi, a0, an, bn):
    """q(φ) = a0 + Σ aₖ cos(kφ) + bₖ sin(kφ)."""
    q = a0
    for k in range(1, len(an) + 1):
        q = q + an[k - 1] * np.cos(k * phi) + bn[k - 1] * np.sin(k * phi)
    return q


def rmse(q_datos, a0, an, bn):
    """Error cuadrático medio del ajuste sobre los puntos del ciclo."""
    phi = 2 * np.pi * np.linspace(0, 1, len(q_datos))
    return np.sqrt(np.mean((fourier(phi, a0, an, bn) - q_datos) ** 2))


def fourier_derivadas(phi, omega, coefs):
    """Serie de Fourier y sus derivadas temporales analíticas.

    phi   : fase ω·t [rad] (array)
    omega : frecuencia angular [rad/s]
    coefs : dict con "a0", "an", "bn"
    Devuelve q, dq, ddq, dddq (en las unidades de los coeficientes: °, °/s, °/s², °/s³).
    """
    a0, an, bn = coefs["a0"], coefs["an"], coefs["bn"]
    phi = np.asarray(phi, dtype=float)
    q = np.full_like(phi, a0, dtype=float)
    dq = np.zeros_like(phi)
    ddq = np.zeros_like(phi)
    dddq = np.zeros_like(phi)
    for k in range(1, len(an) + 1):
        c, s = np.cos(k * phi), np.sin(k * phi)
        a, b, kw = an[k - 1], bn[k - 1], k * omega
        q += a * c + b * s
        dq += kw * (-a * s + b * c)
        ddq += -kw**2 * (a * c + b * s)
        dddq += kw**3 * (a * s - b * c)
    return q, dq, ddq, dddq
