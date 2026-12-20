"""Optimización financiera de una jornada de apuestas.

1. Probabilidad final = mezcla del modelo y del mercado (sin margen). El mercado
   suele acertar más que un modelo de resultados, así que el peso del modelo es
   bajo hasta que un backtest con cuotas de cierre demuestre que aporta.
2. Cartera: como mucho una apuesta por partido (la de mayor EV), stake con Kelly
   fraccional, tope por apuesta y tope de exposición total de la jornada.
3. Riesgo: simulación Monte Carlo del resultado de la jornada, suponiendo que
   acierta la probabilidad final y, como contraste, que acierta el mercado.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from futbol_ml.betting import expected_value, fair_probabilities, kelly_fraction

# Doble oportunidad = suma de dos resultados del 1X2; su probabilidad sin margen sale del 1X2.
DOUBLE_CHANCE = {"1X": ("1", "X"), "X2": ("X", "2"), "12": ("1", "2")}
# Selecciones con probabilidad de mercado sin margen: se pueden mezclar con el modelo.
BLENDABLE = {"1", "X", "2", "BTTS", "NOBTTS", *DOUBLE_CHANCE} | {
    f"{s}{l}" for s in "OU" for l in (0.5, 1.5, 2.5, 3.5, 4.5)
}


@dataclass(frozen=True)
class PortfolioConfig:
    model_weight: float = 0.3      # provisional: ajustarlo con el backtest de CLV
    kelly_fraction: float = 0.25
    max_stake: float = 0.03        # por apuesta, fracción del bankroll
    max_exposure: float = 0.10     # suma de stakes de la jornada
    min_ev: float = 0.03           # EV mínimo (con la probabilidad final) para apostar
    max_odds: float = 6.0          # cuotas muy altas: mucha varianza y más error de modelo


def market_consensus(latest_odds: pd.DataFrame) -> pd.DataFrame:
    """Probabilidad sin margen por partido y selección (promedio entre casas) y la mejor cuota.

    `latest_odds`: una fila por (fixture_id, sportsbook, selection) con su cuota más reciente.
    """
    fair_rows = []
    for (fixture, book), grp in latest_odds.groupby(["fixture_id", "sportsbook"]):
        fair, _ = fair_probabilities(dict(zip(grp["selection"], grp["odds"])))
        fair |= {dc: fair[a] + fair[b] for dc, (a, b) in DOUBLE_CHANCE.items() if a in fair and b in fair}
        fair_rows += [{"fixture_id": fixture, "selection": sel, "p_mercado": p} for sel, p in fair.items()]
    best = latest_odds.groupby(["fixture_id", "selection"], as_index=False)["odds"].max().rename(
        columns={"odds": "mejor_cuota"})
    if not fair_rows:
        return best.assign(p_mercado=np.nan)
    fair = pd.DataFrame(fair_rows).groupby(["fixture_id", "selection"], as_index=False)["p_mercado"].mean()
    return best.merge(fair, on=["fixture_id", "selection"], how="left")


def blend(p_model: pd.Series, p_market: pd.Series, weight: float) -> pd.Series:
    """Mezcla lineal; sin dato de mercado se usa solo el modelo."""
    return (weight * p_model + (1 - weight) * p_market).fillna(p_model)


def min_odds(p: pd.Series | float, min_ev: float) -> pd.Series | float:
    """Cuota mínima para que la apuesta tenga al menos `min_ev` de valor esperado."""
    return (1 + min_ev) / p


def build_slate(candidates: pd.DataFrame, cfg: PortfolioConfig = PortfolioConfig()) -> pd.DataFrame:
    """Elige las apuestas de la jornada y su stake (fracción del bankroll).

    `candidates`: fixture_id, partido, selection, p_modelo, p_mercado, mejor_cuota.
    """
    cand = candidates[candidates["selection"].isin(BLENDABLE) & candidates["mejor_cuota"].notna()].copy()
    # Sin 1X2 de la misma casa no hay probabilidad de mercado para la doble oportunidad: no se apuesta.
    cand = cand[~(cand["selection"].isin(DOUBLE_CHANCE) & cand["p_mercado"].isna())]
    cand["p_final"] = blend(cand["p_modelo"], cand["p_mercado"], cfg.model_weight)
    cand["ev"] = expected_value(cand["p_final"], cand["mejor_cuota"])
    cand["ev_si_mercado"] = expected_value(cand["p_mercado"], cand["mejor_cuota"])
    cand = cand[(cand["ev"] >= cfg.min_ev) & (cand["mejor_cuota"] <= cfg.max_odds)]
    if cand.empty:
        return cand.assign(stake=pd.Series(dtype=float))

    # Una apuesta por partido: las del mismo partido están correlacionadas.
    best = cand.sort_values("ev", ascending=False).groupby("fixture_id").head(1)
    kelly = [kelly_fraction(p, o) for p, o in zip(best["p_final"], best["mejor_cuota"])]
    stake = np.minimum(cfg.kelly_fraction * np.array(kelly), cfg.max_stake)
    total = stake.sum()
    if total > cfg.max_exposure:  # se reparte el tope de la jornada en proporción
        stake = stake * cfg.max_exposure / total
    return best.assign(stake=stake).query("stake > 0").sort_values("ev", ascending=False).reset_index(drop=True)


def simulate_profits(slate: pd.DataFrame, prob_column: str, n: int = 20_000, seed: int = 7) -> np.ndarray:
    """`n` resultados simulados de la jornada (fracción del bankroll), partidos independientes."""
    if slate.empty:
        return np.zeros(n)
    rng = np.random.default_rng(seed)
    probs = slate[prob_column].fillna(slate["p_final"]).to_numpy()
    wins = rng.random((n, len(slate))) < probs
    stakes, odds = slate["stake"].to_numpy(), slate["mejor_cuota"].to_numpy()
    return np.where(wins, stakes * (odds - 1), -stakes).sum(axis=1)


def simulate(slate: pd.DataFrame, prob_column: str, n: int = 20_000, seed: int = 7) -> dict[str, float]:
    """Resumen de la simulación: ganancia esperada, P(perder), percentiles y peor caso."""
    if slate.empty:
        return {"ganancia_esperada": 0.0, "p_perder": 0.0, "p5": 0.0, "mediana": 0.0, "p95": 0.0, "peor": 0.0}
    profit = simulate_profits(slate, prob_column, n, seed)
    stakes = slate["stake"].to_numpy()
    return {
        "ganancia_esperada": float(profit.mean()),
        "p_perder": float((profit < 0).mean()),
        "p5": float(np.percentile(profit, 5)),
        "mediana": float(np.median(profit)),
        "p95": float(np.percentile(profit, 95)),
        "peor": float(-stakes.sum()),
    }
