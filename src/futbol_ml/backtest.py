"""Backtest walk-forward: se reentrena mes a mes con lo ya jugado y se predice el mes siguiente.

Es la prueba más honesta sin cuotas: imita usar el modelo en la vida real, donde
cada predicción solo puede apoyarse en partidos anteriores. Un corte único 80/20
puede tener suerte; el walk-forward evalúa muchos cortes seguidos.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from futbol_ml.config import MatchModelConfig
from futbol_ml.features.matches import is_finished, outcome_label
from futbol_ml.markets import score_matrix
from futbol_ml.models.match_model import OUTCOMES, MatchModel, _log_loss

MIN_TRAIN_MATCHES = 300


def walk_forward(
    features: pd.DataFrame, kinds: tuple[str, ...], cfg: MatchModelConfig = MatchModelConfig(),
    start: str | None = None, min_train: int = MIN_TRAIN_MATCHES,
    half_lives: tuple[float | None, ...] = (None,), groups: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Predicciones fuera de muestra, una fila por partido y modelo.

    Además de los modelos pedidos incluye "base": la frecuencia histórica de
    local/empate/visitante, que es lo mínimo que un modelo debe superar. Cada
    modelo sale dos veces con los mismos λ: "<modelo>" (Poisson independiente,
    ρ = 0) y "<modelo>+dc" (con el ρ estimado ese mes), sea cual sea `cfg.dixon_coles`.
    Cada vida media de `half_lives` distinta de None añade las mismas variantes
    con peso por recencia, con el sufijo "+t<días>d". Cada grupo de `groups` (ver
    match_model.FEATURE_GROUPS) añade el mismo modelo cambiando solo ese grupo (solo
    Poisson independiente): "<modelo>-<grupo>" si el modelo lo usa y se quita,
    "<modelo>+<grupo>" si está en cfg.exclude_features y se añade.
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
        for kind, half_life in ((k, h) for k in kinds for h in half_lives):
            model = MatchModel.fit(train, replace(cfg, half_life_days=half_life, dixon_coles=True), kind)
            suffix = "" if half_life is None else f"+t{half_life:g}d"
            for name, rho in ((f"{kind}{suffix}", 0.0), (f"{kind}+dc{suffix}", model.rho)):
                pred = model.predict(test, rho=rho)
                rows.append(_rows(test, y, name, pred[["p_home", "p_draw", "p_away"]].to_numpy(), month)
                            .assign(rho=rho, xg_home=pred["xg_home"].to_numpy(), xg_away=pred["xg_away"].to_numpy(),
                                    home_goals=test["home_goals"].to_numpy(), away_goals=test["away_goals"].to_numpy(),
                                    **_goal_markets(test, pred, rho)))
        for kind, group in ((k, g) for k in kinds for g in groups):
            adding = group in cfg.exclude_features
            excluded = tuple(g for g in cfg.exclude_features if g != group) if adding else (*cfg.exclude_features, group)
            model = MatchModel.fit(train, replace(cfg, exclude_features=excluded, dixon_coles=False), kind)
            pred = model.predict(test, rho=0.0)
            name = f"{kind}{'+' if adding else '-'}{group}"
            rows.append(_rows(test, y, name, pred[["p_home", "p_draw", "p_away"]].to_numpy(), month)
                        .assign(rho=0.0, xg_home=pred["xg_home"].to_numpy(), xg_away=pred["xg_away"].to_numpy(),
                                home_goals=test["home_goals"].to_numpy(), away_goals=test["away_goals"].to_numpy(),
                                **_goal_markets(test, pred, 0.0)))
    if not rows:
        raise ValueError("No hay suficientes partidos para el backtest; carga más temporadas.")
    return pd.concat(rows, ignore_index=True)


def _goal_markets(test: pd.DataFrame, pred: pd.DataFrame, rho: float) -> dict[str, np.ndarray]:
    """P(más de 2.5 goles) y P(del marcador que salió), para medir los mercados de goles."""
    p_over, p_score = [], []
    for h, a, gh, ga in zip(pred["xg_home"], pred["xg_away"], test["home_goals"], test["away_goals"]):
        m = score_matrix(h, a, rho)
        total = np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1]))
        p_over.append(m[total > 2.5].sum())
        gh, ga = int(gh), int(ga)
        p_score.append(m[gh, ga] if gh < m.shape[0] and ga < m.shape[1] else 1e-6)
    return {"over25": (test["home_goals"] + test["away_goals"] > 2.5).to_numpy(),
            "p_over25": np.array(p_over), "p_score": np.array(p_score)}


def _rows(test: pd.DataFrame, y: pd.Series, model: str, probs: np.ndarray, month) -> pd.DataFrame:
    return pd.DataFrame({
        "fixture_id": test["fixture_id"].to_numpy(), "date": test["date"].to_numpy(),
        "season": test["season"].to_numpy(), "month": str(month), "model": model,
        "result": y.to_numpy(), "p_home": probs[:, 0], "p_draw": probs[:, 1], "p_away": probs[:, 2],
    })


def summarize(preds: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Log loss, Brier y acierto 1X2 por modelo (y opcionalmente por temporada).

    Si hay columnas de goles añade `ll_o2.5` (log loss en más/menos 2.5) y
    `ll_marcador` (−log P del marcador exacto); "base" no las tiene.
    """
    keys = ["model"] + ([by] if by else [])

    def metrics(group: pd.DataFrame) -> pd.Series:
        probs = group[["p_home", "p_draw", "p_away"]].to_numpy()
        onehot = pd.get_dummies(group["result"]).reindex(columns=OUTCOMES, fill_value=0).to_numpy(float)
        predicted = np.array(OUTCOMES)[probs.argmax(axis=1)]
        out = {
            "partidos": len(group),
            "log_loss": _log_loss(group["result"], probs),
            "brier": float(np.mean(np.sum((probs - onehot) ** 2, axis=1))),
            "acierto": float(np.mean(predicted == group["result"].to_numpy())),
            "ll_o2.5": np.nan, "ll_marcador": np.nan,
        }
        if "p_over25" in group and group["p_over25"].notna().all():
            p, hit = np.clip(group["p_over25"].to_numpy(float), 1e-9, 1 - 1e-9), group["over25"].to_numpy(bool)
            out["ll_o2.5"] = float(-np.mean(np.where(hit, np.log(p), np.log(1 - p))))
            out["ll_marcador"] = float(-np.mean(np.log(np.clip(group["p_score"].to_numpy(float), 1e-9, None))))
        return pd.Series(out)

    table = preds.groupby(keys).apply(metrics, include_groups=False)
    return table.sort_values(keys[1:] + ["log_loss"] if by else "log_loss")
