"""Cuotas -> probabilidad implícita, margen de la casa, valor esperado y stake (Kelly).

Todas las cuotas son decimales (formato europeo: 2.20 paga 2.20 por cada 1 apostado).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# Selecciones que juntas cubren todos los resultados: con todas sus cuotas se puede
# medir el margen de la casa y quitarlo (probabilidad "justa").
COMPLEMENTARY_GROUPS = [("1", "X", "2"), ("BTTS", "NOBTTS")] + [
    (f"O{line}", f"U{line}") for line in (0.5, 1.5, 2.5, 3.5, 4.5)
]


@dataclass(frozen=True)
class StakeConfig:
    kelly_fraction: float = 0.25   # Kelly completo es demasiado agresivo si el modelo se equivoca
    max_stake: float = 0.05        # nunca más del 5 % del bankroll en una apuesta
    min_edge: float = 0.0          # EV mínimo para considerar la apuesta


def parse_odds(items: list[str]) -> dict[str, float]:
    """['1=2.20', 'x=3.1', 'o2.5=1.9'] -> {'1': 2.2, 'X': 3.1, 'O2.5': 1.9}."""
    odds = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Cuota mal escrita: {item!r}. Usa SELECCIÓN=CUOTA, p. ej. 1=2.20")
        try:
            price = float(value.replace(",", "."))
        except ValueError as exc:
            raise ValueError(f"Cuota no numérica en {item!r}") from exc
        if price <= 1.0:
            raise ValueError(f"La cuota decimal debe ser mayor que 1: {item!r}")
        odds[key.strip().upper()] = price
    return odds


def expected_value(prob: float, odds: float) -> float:
    """Ganancia esperada por cada 1 apostado."""
    return prob * odds - 1


def kelly_fraction(prob: float, odds: float) -> float:
    """Fracción del bankroll según Kelly completo (0 si no hay ventaja)."""
    b = odds - 1
    return max(0.0, (b * prob - (1 - prob)) / b)


def fair_probabilities(odds: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
    """Quita el margen de la casa en cada grupo completo (método proporcional).

    Devuelve (probabilidad justa por selección, margen por grupo).
    """
    fair, margins = {}, {}
    for group in COMPLEMENTARY_GROUPS:
        if all(key in odds for key in group):
            implied = {key: 1 / odds[key] for key in group}
            booksum = sum(implied.values())
            margins["/".join(group)] = booksum - 1
            fair.update({key: p / booksum for key, p in implied.items()})
    return fair, margins


def evaluate_bets(
    model_probs: dict[str, float], odds: dict[str, float], cfg: StakeConfig = StakeConfig(),
    bankroll: float | None = None,
) -> pd.DataFrame:
    """Tabla por selección: probabilidad del modelo frente a la del mercado, EV y stake."""
    unknown = sorted(set(odds) - set(model_probs))
    if unknown:
        raise ValueError(f"Selecciones desconocidas: {unknown}. Válidas: {sorted(model_probs)}")
    fair, _ = fair_probabilities(odds)
    rows = []
    for key, price in odds.items():
        p = model_probs[key]
        ev = expected_value(p, price)
        stake = min(cfg.kelly_fraction * kelly_fraction(p, price), cfg.max_stake) if ev > cfg.min_edge else 0.0
        rows.append({
            "seleccion": key, "cuota": price, "p_modelo": p, "p_implicita": 1 / price,
            "p_justa": fair.get(key), "cuota_justa_modelo": 1 / p if p > 0 else float("inf"),
            "ev": ev, "stake_%": stake * 100,
            **({"stake": round(stake * bankroll, 2)} if bankroll is not None else {}),
        })
    return pd.DataFrame(rows).sort_values("ev", ascending=False).reset_index(drop=True)
