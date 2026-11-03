"""Variables previas al partido (Elo y forma reciente) sin fuga de información.

Los partidos se recorren en orden cronológico, como si se viviera cada fecha:
antes del partido se toma una foto del estado de los dos equipos (una fila de
variables) y después se actualiza ese estado con el resultado. Así el modelo
nunca ve el futuro, y los partidos pendientes quedan con sus variables listas.
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from futbol_ml.config import FINISHED_STATUSES, MatchModelConfig

FEATURE_COLUMNS = [
    "elo_diff",            # Elo local + ventaja de casa − Elo visitante
    "home_elo",
    "away_elo",
    "home_gf_avg",         # goles a favor / en contra, últimos N partidos
    "home_ga_avg",
    "away_gf_avg",
    "away_ga_avg",
    "home_points_avg",     # puntos por partido, últimos N
    "away_points_avg",
    "home_points_home",    # forma del local jugando de local
    "away_points_away",    # forma del visitante jugando de visitante
    "home_matches_played",
    "away_matches_played",
]


def expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def elo_update(
    home_elo: float, away_elo: float, home_goals: int, away_goals: int, cfg: MatchModelConfig
) -> tuple[float, float]:
    """Devuelve los nuevos ratings. El margen de goles amplía el ajuste (estilo World Football Elo)."""
    expected_home = expected_score(home_elo + cfg.elo_home_advantage, away_elo)
    actual_home = 1.0 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0.0
    margin = abs(home_goals - away_goals)
    multiplier = 1.0 if margin <= 1 else 1.5 if margin == 2 else (11 + margin) / 8
    delta = cfg.elo_k * multiplier * (actual_home - expected_home)
    return home_elo + delta, away_elo - delta


def _points(goals_for: int, goals_against: int) -> int:
    return 3 if goals_for > goals_against else 1 if goals_for == goals_against else 0


def _mean_points(history: deque) -> float:
    return float(np.mean([pts for _, _, pts in history])) if history else np.nan


def _form(history: deque) -> tuple[float, float, float]:
    if not history:
        return np.nan, np.nan, np.nan
    gf, ga, pts = zip(*history)
    return float(np.mean(gf)), float(np.mean(ga)), float(np.mean(pts))


def start_of_season(
    elo: dict[int, float], seasons_played: dict[int, set], team: int, season: int,
    first_season: int, cfg: MatchModelConfig,
) -> None:
    """Ajustes del Elo en el primer partido de un equipo en cada temporada.

    1. Regresión a la media: los planteles cambian entre temporadas, así que el Elo
       vuelve una fracción (`elo_season_regression`) hacia `elo_initial`.
    2. Ascenso: si no jugó la temporada anterior, arranca como recién ascendido
       (o se queda con su Elo si ya era más bajo). En la primera temporada cargada
       no se sabe quién ascendió, así que no se aplica.
    """
    if season in seasons_played[team]:
        return
    if seasons_played[team]:
        elo[team] = cfg.elo_initial + (elo[team] - cfg.elo_initial) * (1 - cfg.elo_season_regression)
    promoted = season > first_season and (season - 1) not in seasons_played[team]
    seasons_played[team].add(season)
    if promoted:
        elo[team] = min(elo[team], cfg.elo_initial + cfg.elo_promoted_offset)


def build_match_features(matches: pd.DataFrame, cfg: MatchModelConfig = MatchModelConfig()) -> pd.DataFrame:
    ordered = matches.sort_values(["date", "fixture_id"]).reset_index(drop=True)
    elo: dict[int, float] = defaultdict(lambda: cfg.elo_initial)
    history: dict[int, deque] = defaultdict(lambda: deque(maxlen=cfg.form_window))
    home_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=cfg.form_window))
    away_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=cfg.form_window))
    played: dict[int, int] = defaultdict(int)
    seasons_played: dict[int, set] = defaultdict(set)
    has_season = "season" in ordered and len(ordered) > 0
    first_season = int(ordered["season"].min()) if has_season else 0

    rows = []
    for match in ordered.itertuples(index=False):
        home, away = match.home_id, match.away_id
        season = int(match.season) if has_season else first_season
        for team in (home, away):
            start_of_season(elo, seasons_played, team, season, first_season, cfg)
        h_gf, h_ga, h_pts = _form(history[home])
        a_gf, a_ga, a_pts = _form(history[away])
        rows.append({
            "home_elo": elo[home],
            "away_elo": elo[away],
            "elo_diff": elo[home] + cfg.elo_home_advantage - elo[away],
            "home_gf_avg": h_gf, "home_ga_avg": h_ga, "home_points_avg": h_pts,
            "away_gf_avg": a_gf, "away_ga_avg": a_ga, "away_points_avg": a_pts,
            "home_points_home": _mean_points(home_history[home]),
            "away_points_away": _mean_points(away_history[away]),
            "home_matches_played": played[home],
            "away_matches_played": played[away],
        })

        if match.status not in FINISHED_STATUSES or pd.isna(match.home_goals):
            continue
        hg, ag = int(match.home_goals), int(match.away_goals)
        elo[home], elo[away] = elo_update(elo[home], elo[away], hg, ag, cfg)
        history[home].append((hg, ag, _points(hg, ag)))
        history[away].append((ag, hg, _points(ag, hg)))
        home_history[home].append((hg, ag, _points(hg, ag)))
        away_history[away].append((ag, hg, _points(ag, hg)))
        played[home] += 1
        played[away] += 1

    features = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    return pd.concat([ordered, features], axis=1)


def is_finished(frame: pd.DataFrame) -> pd.Series:
    return frame["status"].isin(FINISHED_STATUSES) & frame["home_goals"].notna()


def outcome_label(frame: pd.DataFrame) -> pd.Series:
    """'H' victoria local, 'D' empate, 'A' victoria visitante."""
    diff = frame["home_goals"] - frame["away_goals"]
    return pd.Series(np.select([diff > 0, diff == 0], ["H", "D"], "A"), index=frame.index)
