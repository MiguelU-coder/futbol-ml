"""Backtest walk-forward: se reentrena mes a mes con lo ya jugado y se predice el mes siguiente.

Es la prueba más honesta sin cuotas: imita usar el modelo en la vida real, donde
cada predicción solo puede apoyarse en partidos anteriores. Un corte único 80/20
puede tener suerte; el walk-forward evalúa muchos cortes seguidos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from futbol_ml.config import MatchModelConfig
from futbol_ml.features.matches import is_finished, outcome_label
from futbol_ml.models.match_model import OUTCOMES, MatchModel, _log_loss

MIN_TRAIN_MATCHES = 300


def walk_forward(
    features: pd.DataFrame, kinds: tuple[str, ...], cfg: MatchModelConfig = MatchModelConfig(),
    start: str | None = None, min_train: int = MIN_TRAIN_MATCHES,
) -> pd.DataFrame:
    """Predicciones fuera de muestra, una fila por partido y modelo.

    Además de los modelos pedidos incluye "base": la frecuencia histórica de
    local/empate/visitante, que es lo mínimo que un modelo debe superar.
    """
    played = features[is_finished(features)].sort_values("date")
    months = played["date"].dt.tz_convert(None).dt.to_period("M")
    first = pd.Period(start, "M") if start else months.iloc[min(min_train, len(played) - 1)]
    rows = []
    for month in sorted(months[months >= first].unique()):
        train, test = played[months < month], played[months == month]
        if len(train) < min_train or test.empty:
            continue
        y = outcome_label(test)
        base = outcome_label(train).value_counts(normalize=True).reindex(OUTCOMES, fill_value=1e-6)
        rows.append(_rows(test, y, "base", np.tile(base.to_numpy(), (len(test), 1)), month))
        for kind in kinds:
            pred = MatchModel.fit(train, cfg, kind).predict(test)
            rows.append(_rows(test, y, kind, pred[["p_home", "p_draw", "p_away"]].to_numpy(), month))
    if not rows:
        raise ValueError("No hay suficientes partidos para el backtest; carga más temporadas.")
    return pd.concat(rows, ignore_index=True)


def _rows(test: pd.DataFrame, y: pd.Series, model: str, probs: np.ndarray, month) -> pd.DataFrame:
    return pd.DataFrame({
        "fixture_id": test["fixture_id"].to_numpy(), "date": test["date"].to_numpy(),
        "season": test["season"].to_numpy(), "month": str(month), "model": model,
        "result": y.to_numpy(), "p_home": probs[:, 0], "p_draw": probs[:, 1], "p_away": probs[:, 2],
    })


def summarize(preds: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Log loss, Brier y acierto por modelo (y opcionalmente por temporada)."""
    keys = ["model"] + ([by] if by else [])

    def metrics(group: pd.DataFrame) -> pd.Series:
        probs = group[["p_home", "p_draw", "p_away"]].to_numpy()
        onehot = pd.get_dummies(group["result"]).reindex(columns=OUTCOMES, fill_value=0).to_numpy(float)
        predicted = np.array(OUTCOMES)[probs.argmax(axis=1)]
        return pd.Series({
            "partidos": len(group),
            "log_loss": _log_loss(group["result"], probs),
            "brier": float(np.mean(np.sum((probs - onehot) ** 2, axis=1))),
            "acierto": float(np.mean(predicted == group["result"].to_numpy())),
        })

    table = preds.groupby(keys).apply(metrics, include_groups=False)
    return table.sort_values(keys[1:] + ["log_loss"] if by else "log_loss")
