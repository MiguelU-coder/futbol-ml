"""Modelo de partidos: dos regresores de goles (local y visitante).

Dos variantes con la misma salida (goles esperados λ):
- "poisson": regresión de Poisson lineal (GLM), simple y estable.
- "xgb": XGBoost con objetivo Poisson; capta relaciones no lineales e interacciones.

De los goles esperados se obtienen las probabilidades 1X2 (y el resto de mercados)
con una matriz de Poisson con la corrección de Dixon-Coles (ρ, ver markets.py),
que se estima por máxima verosimilitud sobre los partidos de entrenamiento con
los λ ya ajustados. Se evalúa con un corte temporal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from futbol_ml.config import LEAGUES, MatchModelConfig
from futbol_ml.features.matches import FEATURE_COLUMNS, is_finished, outcome_label
from futbol_ml.features.venues import ALTITUDE_COLUMNS, VENUE_COLUMNS
from futbol_ml.markets import dixon_coles_tau, rho_bounds

# div_*: indicador de liga (cada liga tiene su propia tasa de goles y empates).
DIV_COLUMNS = [f"div_{league_id}" for league_id in sorted(set(LEAGUES.values()))]
_SHOT_FORM = [c for c in FEATURE_COLUMNS if "_xg_" in c or "_sot_" in c]
_REST = [c for c in FEATURE_COLUMNS if c.endswith("_rest_days")]
# Grupos de variables: `MatchModelConfig.exclude_features` y `backtest --without` los quitan por nombre.
# *_matches_played queda fuera: crece con el tiempo y actúa como un reloj, no como nivel.
# En el backtest walk-forward quitarla bajó el log loss (Poisson 1.0291 -> 1.0251, XGBoost 1.0364 -> 1.0300).
FEATURE_GROUPS: dict[str, list[str]] = {
    "elo": ["elo_diff", "home_elo", "away_elo"],
    "forma": [c for c in FEATURE_COLUMNS
              if c not in _SHOT_FORM + _REST and not c.endswith("_matches_played") and "elo" not in c],
    "xg": _SHOT_FORM,
    "descanso": _REST,
    "estadio": VENUE_COLUMNS,
    "altitud": ALTITUDE_COLUMNS,
    "liga": DIV_COLUMNS,
}
MODEL_COLUMNS = [c for columns in FEATURE_GROUPS.values() for c in columns]


def model_columns(exclude: tuple[str, ...] = ()) -> list[str]:
    unknown = set(exclude) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"Grupos de variables desconocidos: {sorted(unknown)}. Usa {sorted(FEATURE_GROUPS)}")
    return [c for group, columns in FEATURE_GROUPS.items() if group not in exclude for c in columns]
MODEL_KINDS = ("poisson", "xgb")
DEFAULT_KIND = "poisson"

OUTCOMES = ["H", "D", "A"]


def _log_loss(y_true: pd.Series, probs: np.ndarray) -> float:
    """log_loss de sklearn ordena las etiquetas alfabéticamente (A, D, H): reordenamos columnas."""
    order = np.argsort(OUTCOMES)
    return log_loss(y_true, probs[:, order], labels=sorted(OUTCOMES))


def outcome_probabilities(
    lambda_home: np.ndarray, lambda_away: np.ndarray, max_goals: int, rho: float = 0.0,
) -> np.ndarray:
    """Matriz (n, 3) con P(local), P(empate), P(visitante) (Dixon-Coles con `rho`)."""
    goals = np.arange(max_goals + 1)
    p_home = poisson.pmf(goals[None, :], lambda_home[:, None])
    p_away = poisson.pmf(goals[None, :], lambda_away[:, None])
    joint = p_home[:, :, None] * p_away[:, None, :]
    if rho:
        low = goals[:2]
        tau = dixon_coles_tau(low[None, :, None], low[None, None, :],
                              lambda_home[:, None, None], lambda_away[:, None, None], rho)
        joint[:, :2, :2] *= np.clip(tau, 0, None)
    home_win = np.tril(np.ones((max_goals + 1, max_goals + 1)), -1)
    draw = np.eye(max_goals + 1)
    probs = np.stack([
        (joint * home_win).sum(axis=(1, 2)),
        (joint * draw).sum(axis=(1, 2)),
        (joint * home_win.T).sum(axis=(1, 2)),
    ], axis=1)
    return probs / probs.sum(axis=1, keepdims=True)


def _model_inputs(frame: pd.DataFrame, columns: list[str] = MODEL_COLUMNS) -> pd.DataFrame:
    """Columnas del modelo; las de estadio quedan vacías si no se importaron datos de referencia."""
    missing = {col: np.nan for col in VENUE_COLUMNS + ALTITUDE_COLUMNS if col not in frame}
    league = frame["league_id"] if "league_id" in frame else pd.Series(-1, index=frame.index)
    divs = {col: (league == int(col.removeprefix("div_"))).astype(float) for col in DIV_COLUMNS}
    return frame.assign(**missing, **divs)[columns].astype(float)


RHO_LIMIT = 0.3  # |ρ| razonable; en ligas europeas suele salir entre -0.15 y 0


def recency_weights(dates: pd.Series, half_life_days: float | None) -> np.ndarray | None:
    """Peso 0.5^(antigüedad / vida media), con antigüedad contada desde el partido más reciente."""
    if half_life_days is None:
        return None
    age = (dates.max() - dates).dt.total_seconds().to_numpy() / 86400
    return 0.5 ** (age / half_life_days)


def fit_rho(home_goals, away_goals, lambda_home, lambda_away, weights=None) -> float:
    """ρ de Dixon-Coles por máxima verosimilitud con los λ fijos.

    La parte de Poisson de la verosimilitud no depende de ρ, así que basta con
    maximizar la suma (ponderada) de log τ (τ conserva la probabilidad total).
    """
    x, y = np.asarray(home_goals, float), np.asarray(away_goals, float)
    lh, la = np.asarray(lambda_home, float), np.asarray(lambda_away, float)
    w = np.ones_like(x) if weights is None else np.asarray(weights, float)
    low, high = rho_bounds(lh, la)
    low, high = max(low + 1e-6, -RHO_LIMIT), min(high - 1e-6, RHO_LIMIT)
    if low >= high:
        return 0.0
    low_score = (x <= 1) & (y <= 1)  # solo estos marcadores tienen τ ≠ 1
    x, y, lh, la, w = x[low_score], y[low_score], lh[low_score], la[low_score], w[low_score]

    def neg_loglik(rho: float) -> float:
        return -float(np.sum(w * np.log(dixon_coles_tau(x, y, lh, la, rho))))

    return float(minimize_scalar(neg_loglik, bounds=(low, high), method="bounded").x)


def _fit_regressor(kind: str, x: pd.DataFrame, y: pd.Series, weights: np.ndarray | None):
    model = _make_regressor(kind)
    if weights is None:
        return model.fit(x, y)
    if kind == "poisson":
        return model.fit(x, y, poissonregressor__sample_weight=weights)
    return model.fit(x, y, sample_weight=weights)


def _make_regressor(kind: str) -> Pipeline | XGBRegressor:
    if kind == "poisson":
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
            PoissonRegressor(alpha=1e-3, max_iter=500),
        )
    if kind == "xgb":
        # Árboles poco profundos y aprendizaje lento: con ~1500 partidos sobreajusta fácil.
        return XGBRegressor(
            objective="count:poisson", n_estimators=400, learning_rate=0.03, max_depth=3,
            min_child_weight=10, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
            random_state=42, n_jobs=4,
        )
    raise ValueError(f"Modelo desconocido: {kind!r}. Usa {MODEL_KINDS}")


@dataclass(frozen=True)
class MatchModel:
    home_model: Pipeline | XGBRegressor
    away_model: Pipeline | XGBRegressor
    cfg: MatchModelConfig
    kind: str = "poisson"
    # Modelos guardados antes de Dixon-Coles no tienen este atributo y usan el valor por defecto.
    rho: float = 0.0

    @property
    def columns(self) -> list[str]:
        # Modelos guardados antes de los grupos de variables no tienen exclude_features en su cfg.
        return model_columns(getattr(self.cfg, "exclude_features", ()))

    @classmethod
    def fit(cls, train: pd.DataFrame, cfg: MatchModelConfig = MatchModelConfig(), kind: str = "poisson") -> "MatchModel":
        x = _model_inputs(train, model_columns(cfg.exclude_features))
        y_home, y_away = train["home_goals"].astype(float), train["away_goals"].astype(float)
        weights = recency_weights(train["date"], cfg.half_life_days)
        home = _fit_regressor(kind, x, y_home, weights)
        away = _fit_regressor(kind, x, y_away, weights)
        rho = fit_rho(y_home, y_away, home.predict(x), away.predict(x), weights) if cfg.dixon_coles else 0.0
        return cls(home, away, cfg, kind, rho)

    def contributions(self, frame: pd.DataFrame, side: str) -> pd.DataFrame:
        """Aporte de cada variable al log de los goles esperados (valores SHAP).

        Para "xgb" son los SHAP exactos de los árboles (TreeSHAP); para "poisson",
        coeficiente × valor estandarizado, que en un modelo lineal es lo mismo.
        Las columnas suman log(λ) junto con "base".
        """
        model = self.home_model if side == "home" else self.away_model
        x = _model_inputs(frame, self.columns)
        if self.kind == "xgb":
            import xgboost as xgb

            raw = model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)
            return pd.DataFrame(raw, columns=self.columns + ["base"], index=frame.index)
        imputer, scaler, glm = model.steps[0][1], model.steps[1][1], model.steps[2][1]
        z = scaler.transform(imputer.transform(x))
        contrib = pd.DataFrame(z * glm.coef_, columns=self.columns, index=frame.index)
        return contrib.assign(base=glm.intercept_)

    def predict(self, frame: pd.DataFrame, rho: float | None = None) -> pd.DataFrame:
        """λ y 1X2 por partido; la columna `rho` se pasa a markets.* para el resto de mercados.

        `rho` fuerza otro valor (p. ej. 0.0 para Poisson independiente en el backtest).
        """
        rho = self.rho if rho is None else rho
        x = _model_inputs(frame, self.columns)
        lam_home = self.home_model.predict(x)
        lam_away = self.away_model.predict(x)
        probs = outcome_probabilities(lam_home, lam_away, self.cfg.max_goals, rho)
        return pd.DataFrame({
            "xg_home": lam_home, "xg_away": lam_away,
            "p_home": probs[:, 0], "p_draw": probs[:, 1], "p_away": probs[:, 2], "rho": rho,
        }, index=frame.index)


def temporal_split(finished: pd.DataFrame, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = finished.sort_values("date")
    cut = int(len(ordered) * (1 - test_fraction))
    return ordered.iloc[:cut], ordered.iloc[cut:]


def evaluate(model: MatchModel, train: pd.DataFrame, test: pd.DataFrame) -> dict[str, float]:
    y_true = outcome_label(test)
    probs = model.predict(test)[["p_home", "p_draw", "p_away"]].to_numpy()
    predicted = np.array(OUTCOMES)[probs.argmax(axis=1)]

    base_rates = outcome_label(train).value_counts(normalize=True).reindex(OUTCOMES, fill_value=1e-6)
    baseline = np.tile(base_rates.to_numpy(), (len(test), 1))
    onehot = pd.get_dummies(y_true).reindex(columns=OUTCOMES, fill_value=0).to_numpy(dtype=float)

    return {
        "n_train": float(len(train)),
        "n_test": float(len(test)),
        "log_loss": _log_loss(y_true, probs),
        "log_loss_baseline": _log_loss(y_true, baseline),
        "brier": float(np.mean(np.sum((probs - onehot) ** 2, axis=1))),
        "brier_baseline": float(np.mean(np.sum((baseline - onehot) ** 2, axis=1))),
        "accuracy": accuracy_score(y_true, predicted),
    }


def train_and_evaluate(
    features: pd.DataFrame, cfg: MatchModelConfig = MatchModelConfig(), kind: str = "poisson",
) -> tuple[MatchModel, dict[str, float]]:
    """Evalúa con corte temporal y devuelve un modelo final reentrenado con todos los partidos."""
    finished = features[is_finished(features)]
    if len(finished) < 50:
        raise ValueError(f"Se necesitan al menos 50 partidos terminados; hay {len(finished)}.")
    train, test = temporal_split(finished, cfg.test_fraction)
    metrics = evaluate(MatchModel.fit(train, cfg, kind), train, test)
    return MatchModel.fit(finished, cfg, kind), metrics
