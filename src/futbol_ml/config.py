"""Configuración central: ligas, rutas y parámetros de los modelos."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

API_BASE_URL = "https://v3.football.api-sports.io"
API_KEY_ENV = "API_FOOTBALL_KEY"

# Cada fuente usa sus propios IDs de liga y de equipo; no se mezclan en la misma liga.
SOURCE_LEAGUES: dict[str, dict[str, int]] = {
    "apifootball": {"champions": 2, "colombia": 239},  # verificar con: futbol-ml leagues
    "thesportsdb": {"colombia": 4497},
}
DEFAULT_SOURCE = {"champions": "apifootball", "colombia": "thesportsdb"}

# Alias para analizar (teams, predict...): la liga guardada por la fuente por defecto.
LEAGUES: dict[str, int] = {
    alias: SOURCE_LEAGUES[source][alias] for alias, source in DEFAULT_SOURCE.items()
}

DATA_DIR = Path(os.environ.get("FUTBOL_ML_DATA", "data"))
ARTIFACTS_DIR = Path(os.environ.get("FUTBOL_ML_ARTIFACTS", "artifacts"))
DB_PATH = DATA_DIR / "futbol.db"
CACHE_DIR = DATA_DIR / "cache"

FINISHED_STATUSES = frozenset({"FT", "AET", "PEN"})


@dataclass(frozen=True)
class MatchModelConfig:
    elo_k: float = 20.0
    elo_home_advantage: float = 60.0
    elo_initial: float = 1500.0
    # Al empezar cada temporada el Elo vuelve esta fracción hacia elo_initial, y un equipo que
    # asciende (o vuelve tras descender) arranca en elo_initial + elo_promoted_offset.
    # Backtest walk-forward Liga BetPlay 2023-2026 (log loss, Poisson): sin ajustes 1.0301,
    # regresión 0.2 1.0292, ambos ajustes 1.0291, regresión 0.33 1.0288 (diferencia mínima).
    elo_season_regression: float = 0.2
    elo_promoted_offset: float = -80.0
    form_window: int = 5
    # La forma (goles a favor/en contra recientes) mezcla goles reales y xG: esta fracción es xG.
    # Backtest 2023-2026 (1317 partidos, Poisson): 0.5 mejora 1X2 (-0.0017, IC -0.0039 a +0.0008),
    # más/menos 2.5 (-0.0012) y marcador (-0.0004); ninguna diferencia sale del azar, pero todas
    # van en la misma dirección y no añade variables. 0 = solo goles.
    xg_form_weight: float = 0.5
    # Media de xG y tiros a puerta (grupo "xg", apagado por defecto).
    xg_window: int = 10
    # Media de la liga contra la que se comparan: ~media temporada (cada partido son 2 registros).
    league_window: int = 400
    # Días de descanso: más de 3 semanas (inicio de torneo) cuentan como 3 semanas.
    rest_cap_days: float = 21.0
    # Grupos de variables que el modelo no usa (ver match_model.FEATURE_GROUPS). `backtest --groups`
    # prueba a quitar o añadir cada grupo. Backtest 2023-2026 (Poisson, frente al modelo sin el grupo):
    # - xg (medias de xG y tiros a puerta como variables aparte): empeora más/menos 2.5
    #   (+0.0086, IC +0.0032 a +0.0156) y marcador (+0.0130); 1X2 sin cambio. También relativas a la liga.
    # - descanso: empeora el marcador (+0.0045, IC +0.0006 a +0.0088); 1X2 sin cambio.
    # - altitud: 1X2 +0.0015 (IC -0.0000 a +0.0028), casi peor. El Elo y la ventaja de local ya la recogen.
    exclude_features: tuple[str, ...] = ("xg", "descanso", "altitud")
    # Corrección de Dixon-Coles a la matriz de marcadores (ρ se estima al entrenar).
    # Backtest Liga BetPlay 2023-2026 (1313 partidos, Poisson): empeora el marcador exacto
    # (+0.0038 log loss, IC 95 % +0.0002 a +0.0080) y no mejora el 1X2 → desactivada.
    # La Liga BetPlay tiene menos 0-0 de lo que da Poisson (9.8 % frente a 10.7 %) y ρ < 0 los sube.
    dixon_coles: bool = False
    # Peso por recencia: un partido de hace `half_life_days` días cuenta la mitad que uno de hoy.
    # None = todos pesan igual. Se elige con `futbol-ml backtest --half-life ...`.
    # Backtest 2023-2026: 365 días empeora el 1X2 (+0.0031, IC +0.0011 a +0.0050) y 180 más → sin peso.
    half_life_days: float | None = None
    max_goals: int = 10
    test_fraction: float = 0.2


@dataclass(frozen=True)
class PlayerModelConfig:
    min_minutes: int = 450
    test_fraction: float = 0.2
    random_state: int = 42


def get_api_key() -> str:
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        raise RuntimeError(
            f"Falta la variable de entorno {API_KEY_ENV}. "
            "Consigue una clave en https://dashboard.api-football.com"
        )
    return key


def resolve_league(value: str, source: str | None = None) -> int:
    """Acepta un alias ('champions', 'colombia') o un ID numérico.

    Con `source`, el alias se traduce al ID de liga de esa fuente.
    """
    aliases = SOURCE_LEAGUES[source] if source else LEAGUES
    if value.lower() in aliases:
        return aliases[value.lower()]
    if value.isdigit():
        return int(value)
    raise ValueError(f"Liga desconocida: {value!r}. Usa {sorted(aliases)} o un ID numérico.")
