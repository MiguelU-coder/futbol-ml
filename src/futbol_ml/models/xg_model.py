"""Goles esperados (xG) de cada tiro: regresión logística sobre los atributos del relato de Opta.

Un tiro desde el área chica entra mucho más que uno desde fuera del área, y un
cabezazo menos que un remate con el pie desde el mismo sitio. La regresión aprende
esas tasas con los tiros de la propia Liga BetPlay: zona, cabeza o pie, cómo llegó
el balón (centro, pase filtrado, contraataque, balón parado), penalti y tiro libre directo.

Sin mirar el futuro: el xG de los tiros de una temporada se calcula con un modelo
entrenado solo con las temporadas anteriores. La primera temporada cargada no tiene
anteriores y usa sus propios tiros (avisa en el registro).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

log = logging.getLogger(__name__)

CATEGORICAL = ["zone", "body", "assist"]
BINARY = ["free_kick"]
MIN_TRAIN_SHOTS = 2000


def design_matrix(shots: pd.DataFrame) -> pd.DataFrame:
    """Variables indicadoras de cada atributo (todas las categorías conocidas, en orden fijo)."""
    from futbol_ml.espn import ASSISTS, ZONES

    categories = {
        "zone": sorted({label for _, label in ZONES} | {"penalti", "otra"}),
        "body": ["cabeza", "pie"],
        "assist": sorted({label for _, label in ASSISTS} | {"ninguna"}),
    }
    columns = {f"{col}={value}": (shots[col] == value).astype(float)
               for col, values in categories.items() for value in values}
    columns.update({col: shots[col].astype(float) for col in BINARY})
    return pd.DataFrame(columns, index=shots.index)


def fit_xg(shots: pd.DataFrame) -> LogisticRegression:
    # Regularización suave: las zonas raras (ángulo difícil, área chica) tienen pocos tiros.
    return LogisticRegression(C=1.0, max_iter=1000).fit(design_matrix(shots), shots["goal"].astype(int))


def shot_xg(shots: pd.DataFrame) -> pd.Series:
    """xG de cada tiro; los de cada temporada, con un modelo de las temporadas anteriores."""
    xg = pd.Series(np.nan, index=shots.index, name="xg")
    seasons = sorted(shots["season"].unique())
    for season in seasons:
        current = shots["season"] == season
        past = shots[shots["season"] < season]
        if len(past) < MIN_TRAIN_SHOTS:
            log.warning("xG %d: sin tiros de temporadas anteriores suficientes; se usa la propia temporada", season)
            past = shots[shots["season"] <= season]
        if past["goal"].nunique() < 2:
            continue
        xg[current] = fit_xg(past).predict_proba(design_matrix(shots[current]))[:, 1]
    return xg


def add_match_xg(matches: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """Añade home_xg y away_xg (suma del xG de sus tiros) a cada partido de `matches`.

    Un equipo sin tiros en un partido con relato suma 0; un partido sin relato queda en NaN.
    """
    table = shots.pivot_table(index="espn_id", columns="side", values="xg", aggfunc="sum", fill_value=0.0)
    table = table.reindex(columns=["home", "away"], fill_value=0.0).set_axis(["home_xg", "away_xg"], axis=1)
    return matches.drop(columns=["home_xg", "away_xg"], errors="ignore").merge(
        table, left_on="espn_id", right_index=True, how="left")
