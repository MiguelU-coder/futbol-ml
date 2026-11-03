"""Mercados de apuestas a partir de los goles esperados de cada equipo.

El modelo da λ (goles esperados) del local y del visitante. Suponiendo goles
Poisson independientes se arma la matriz de marcadores P(local=i, visita=j), y
de ahí sale cualquier mercado: 1X2, doble oportunidad, más/menos, ambos marcan
y marcador exacto.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import poisson

MAX_GOALS = 10
GOAL_LINES = (0.5, 1.5, 2.5, 3.5, 4.5)


def score_matrix(lambda_home: float, lambda_away: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Matriz (max_goals+1)² con P(marcador i-j), normalizada para que sume 1."""
    goals = np.arange(max_goals + 1)
    matrix = np.outer(poisson.pmf(goals, lambda_home), poisson.pmf(goals, lambda_away))
    return matrix / matrix.sum()


def market_probabilities(lambda_home: float, lambda_away: float) -> dict[str, float]:
    """Probabilidad de cada selección, con claves como las que acepta el comando `value`."""
    m = score_matrix(lambda_home, lambda_away)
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


def top_scores(lambda_home: float, lambda_away: float, n: int = 5) -> list[tuple[str, float]]:
    """Los `n` marcadores más probables, p. ej. [("1-0", 0.12), ...]."""
    m = score_matrix(lambda_home, lambda_away)
    flat = np.argsort(m, axis=None)[::-1][:n]
    return [(f"{i}-{j}", float(m[i, j])) for i, j in zip(*np.unravel_index(flat, m.shape))]
