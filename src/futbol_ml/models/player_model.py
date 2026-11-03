"""Modelo de jugadores: proyecta goles + asistencias por 90 de la próxima temporada.

Se compara contra la referencia ingenua "repetirá lo de esta temporada" para
saber si el modelo aporta algo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from futbol_ml.config import PlayerModelConfig
from futbol_ml.features.players import FEATURE_COLUMNS, TARGET_COLUMN, build_training_pairs

MIN_TRAINING_PAIRS = 30


@dataclass(frozen=True)
class PlayerModel:
    regressor: HistGradientBoostingRegressor
    cfg: PlayerModelConfig

    @classmethod
    def fit(cls, pairs: pd.DataFrame, cfg: PlayerModelConfig = PlayerModelConfig()) -> "PlayerModel":
        regressor = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
            l2_regularization=1.0, random_state=cfg.random_state,
        )
        # Pondera por minutos: un jugador con 3000' es más fiable que uno con 500'.
        regressor.fit(pairs[FEATURE_COLUMNS], pairs[TARGET_COLUMN], sample_weight=pairs["minutes"])
        return cls(regressor, cfg)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.clip(self.regressor.predict(features[FEATURE_COLUMNS]), 0, None)


def evaluate(model: PlayerModel, test: pd.DataFrame) -> dict[str, float]:
    y_true = test[TARGET_COLUMN]
    weights = test["minutes"]
    return {
        "n_test": float(len(test)),
        "mae": mean_absolute_error(y_true, model.predict(test), sample_weight=weights),
        "mae_baseline_same_as_last": mean_absolute_error(y_true, test["ga_p90"], sample_weight=weights),
    }


def train_and_evaluate(features: pd.DataFrame, cfg: PlayerModelConfig = PlayerModelConfig()) -> tuple[PlayerModel, dict[str, float]]:
    pairs = build_training_pairs(features, cfg.min_minutes)
    if len(pairs) < MIN_TRAINING_PAIRS:
        raise ValueError(
            f"Solo hay {len(pairs)} pares temporada->siguiente. Carga al menos dos temporadas consecutivas de la misma liga."
        )
    # Corte temporal: las temporadas más recientes quedan para evaluar.
    seasons = sorted(pairs["season"].unique())
    test_seasons = seasons[-max(1, round(len(seasons) * cfg.test_fraction)):]
    is_test = pairs["season"].isin(test_seasons)
    if is_test.all():
        is_test = pd.Series(np.random.default_rng(cfg.random_state).random(len(pairs)) < cfg.test_fraction, index=pairs.index)
    metrics = evaluate(PlayerModel.fit(pairs[~is_test], cfg), pairs[is_test])
    return PlayerModel.fit(pairs, cfg), metrics


def project_players(model: PlayerModel, features: pd.DataFrame, min_minutes: int) -> pd.DataFrame:
    """Proyección para la temporada siguiente a la última disponible de cada liga."""
    latest = features.groupby("league_id")["season"].transform("max")
    current = features[(features["season"] == latest) & (features["minutes"] >= min_minutes)]
    projected = current.assign(projected_ga_p90=model.predict(current))
    columns = ["name", "team_name", "position", "age", "league_id", "season", "minutes", "ga_p90", "projected_ga_p90"]
    return projected[columns].sort_values("projected_ga_p90", ascending=False)
