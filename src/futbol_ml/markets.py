"""Mercados de apuestas a partir de los goles esperados de cada equipo.

El modelo da λ (goles esperados) del local y del visitante. Con goles Poisson
se arma la matriz de marcadores P(local=i, visita=j), y de ahí sale cualquier
mercado: 1X2, doble oportunidad, más/menos, ambos marcan y marcador exacto.

Corrección de Dixon-Coles (1997): los goles de los dos equipos no son del todo
independientes; en la práctica hay más 0-0 y 1-1 (y menos 1-0/0-1) de lo que da
el producto de dos Poisson. Un parámetro ρ reajusta solo esos cuatro marcadores
sin cambiar la suma total. ρ = 0 es Poisson independiente; ρ < 0 sube los empates
bajos.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import poisson

MAX_GOALS = 10
GOAL_LINES = (0.5, 1.5, 2.5, 3.5, 4.5)


def rho_bounds(lambda_home, lambda_away) -> tuple[float, float]:
    """Rango de ρ que deja positivos los cuatro factores de Dixon-Coles para todos los partidos."""
    lh, la = np.asarray(lambda_home, float), np.asarray(lambda_away, float)
    low = float(np.max(np.maximum(-1 / lh, -1 / la)))
    high = float(np.min(np.minimum(1 / (lh * la), 1.0)))
    return low, high


def dixon_coles_tau(home_goals, away_goals, lambda_home, lambda_away, rho: float) -> np.ndarray:
    """Factor τ que multiplica P(i)·P(j); vale 1 salvo en 0-0, 1-0, 0-1 y 1-1."""
    x, y = np.asarray(home_goals), np.asarray(away_goals)
    lh, la = np.asarray(lambda_home, float), np.asarray(lambda_away, float)
    tau = np.where((x == 0) & (y == 0), 1 - lh * la * rho, 1.0)
    tau = np.where((x == 0) & (y == 1), 1 + lh * rho, tau)
    tau = np.where((x == 1) & (y == 0), 1 + la * rho, tau)
    return np.where((x == 1) & (y == 1), 1 - rho, tau)


def score_matrix(
    lambda_home: float, lambda_away: float, rho: float = 0.0, max_goals: int = MAX_GOALS,
) -> np.ndarray:
    """Matriz (max_goals+1)² con P(marcador i-j) (Dixon-Coles con `rho`), normalizada a 1."""
    goals = np.arange(max_goals + 1)
    matrix = np.outer(poisson.pmf(goals, lambda_home), poisson.pmf(goals, lambda_away))
    if rho:
        matrix[:2, :2] *= dixon_coles_tau(goals[:2, None], goals[None, :2], lambda_home, lambda_away, rho)
    matrix = np.clip(matrix, 0, None)
    return matrix / matrix.sum()


def market_probabilities(lambda_home: float, lambda_away: float, rho: float = 0.0) -> dict[str, float]:
    """Probabilidad de cada selección, con claves como las que acepta el comando `value`."""
    m = score_matrix(lambda_home, lambda_away, rho)
    home, draw, away = np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()
    total = np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1]))
    btts = m[1:, 1:].sum()

    probs = {
        "1": home, "X": draw, "2": away,
        "1X": home + draw, "X2": draw + away, "12": home + away,
        "BTTS": btts, "NOBTTS": 1 - btts,
    }
    for line in GOAL_LINES:
        over = m[total > line].sum()
        probs[f"O{line}"] = over
        probs[f"U{line}"] = 1 - over
    return {key: float(value) for key, value in probs.items()}


def top_scores(lambda_home: float, lambda_away: float, n: int = 5, rho: float = 0.0) -> list[tuple[str, float]]:
    """Los `n` marcadores más probables, p. ej. [("1-0", 0.12), ...]."""
    m = score_matrix(lambda_home, lambda_away, rho)
    flat = np.argsort(m, axis=None)[::-1][:n]
    return [(f"{i}-{j}", float(m[i, j])) for i, j in zip(*np.unravel_index(flat, m.shape))]
