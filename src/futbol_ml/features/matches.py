"""Variables previas al partido (Elo, forma reciente, xG y descanso) sin fuga de información.

Los partidos se recorren en orden cronológico, como si se viviera cada fecha:
antes del partido se toma una foto del estado de los dos equipos (una fila de
variables) y después se actualiza ese estado con el resultado. Así el modelo
nunca ve el futuro, y los partidos pendientes quedan con sus variables listas.

El xG y los tiros a puerta (columnas home_xg, home_sot... que añade
storage.load_matches desde ESPN) miden mejor el nivel que los goles: un equipo que
genera mucho y no marca suele empezar a marcar. Por eso la forma (gf/ga) mezcla
goles y xG (`xg_form_weight`). Las medias de xG y tiros a puerta como variables
aparte (*_rel) se calculan también, pero el modelo no las usa por defecto (ver
config.exclude_features). Si un partido no tiene esas
estadísticas, no entra en la media (la media sigue con los demás). Van divididas
por la media reciente de la liga (1 = equipo promedio): el nivel del xG cambia
entre temporadas (cada una usa un modelo de xG distinto y la liga marca más o
menos) y en valores absolutos el modelo de goles aprendía una escala equivocada.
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
    "home_gf_avg",         # goles a favor / en contra, últimos N (mezclados con xG, `xg_form_weight`)
    "home_ga_avg",
    "away_gf_avg",
    "away_ga_avg",
    "home_points_avg",     # puntos por partido, últimos N
    "away_points_avg",
    "home_points_home",    # forma del local jugando de local
    "away_points_away",    # forma del visitante jugando de visitante
    "home_matches_played",
    "away_matches_played",
    "home_xg_for_rel",     # xG a favor / en contra, últimos `xg_window` partidos con datos,
    "home_xg_against_rel", # dividido por la media de la liga (últimos `league_window` registros)
    "away_xg_for_rel",
    "away_xg_against_rel",
    "home_sot_for_rel",    # tiros a puerta a favor / en contra, igual
    "home_sot_against_rel",
    "away_sot_for_rel",
    "away_sot_against_rel",
    "home_rest_days",      # días desde su último partido (tope `rest_cap_days`)
    "away_rest_days",
]
# Estadísticas de partido que alimentan las medias de arriba (prefijo home_/away_).
SHOT_STATS = ("xg", "sot")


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


def _shot_form(history: deque, league: deque) -> dict[str, float]:
    """Medias de xG y tiros a puerta a favor y en contra, relativas a la media de la liga."""
    if not history or not league:
        return {f"{stat}_{kind}_rel": np.nan for stat in SHOT_STATS for kind in ("for", "against")}
    team = pd.DataFrame(list(history), dtype=float).mean().to_numpy()  # xg_for, xg_against, sot_for, sot_against
    xg_mean, sot_mean = pd.DataFrame(list(league), dtype=float).mean().to_numpy()  # por equipo y partido
    return {"xg_for_rel": team[0] / xg_mean, "xg_against_rel": team[1] / xg_mean,
            "sot_for_rel": team[2] / sot_mean, "sot_against_rel": team[3] / sot_mean}


def _shot_stats(match) -> tuple[float, float, float, float] | None:
    """(xg local, xg visitante, a puerta local, a puerta visitante) o None si no hay xG."""
    values = [getattr(match, f"{side}_{stat}", np.nan) for stat in SHOT_STATS for side in ("home", "away")]
    return None if pd.isna(values[0]) or pd.isna(values[1]) else tuple(float(v) for v in values)


def _rest_days(last_played: dict, team: int, when: pd.Timestamp, cap: float) -> float:
    if team not in last_played:
        return np.nan
    return min((when - last_played[team]).total_seconds() / 86400, cap)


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
    shot_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=cfg.xg_window))
    league_shots: deque = deque(maxlen=cfg.league_window)  # (xg, a puerta) de cada equipo en cada partido
    last_played: dict[int, pd.Timestamp] = {}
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
        h_shots, a_shots = _shot_form(shot_history[home], league_shots), _shot_form(shot_history[away], league_shots)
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
            **{f"home_{k}": v for k, v in h_shots.items()},
            **{f"away_{k}": v for k, v in a_shots.items()},
            "home_rest_days": _rest_days(last_played, home, match.date, cfg.rest_cap_days),
            "away_rest_days": _rest_days(last_played, away, match.date, cfg.rest_cap_days),
        })

        if match.status not in FINISHED_STATUSES or pd.isna(match.home_goals):
            continue
        hg, ag = int(match.home_goals), int(match.away_goals)
        elo[home], elo[away] = elo_update(elo[home], elo[away], hg, ag, cfg)
        stats = _shot_stats(match)
        w = cfg.xg_form_weight if stats is not None else 0.0
        form_h = (1 - w) * hg + w * stats[0] if w else hg  # "goles" del local para la forma
        form_a = (1 - w) * ag + w * stats[1] if w else ag
        history[home].append((form_h, form_a, _points(hg, ag)))
        history[away].append((form_a, form_h, _points(ag, hg)))
        home_history[home].append((hg, ag, _points(hg, ag)))
        away_history[away].append((ag, hg, _points(ag, hg)))
        played[home] += 1
        played[away] += 1
        last_played[home] = last_played[away] = match.date
        if stats is not None:
            xg_h, xg_a, sot_h, sot_a = stats
            shot_history[home].append((xg_h, xg_a, sot_h, sot_a))
            shot_history[away].append((xg_a, xg_h, sot_a, sot_h))
            league_shots.extend([(xg_h, sot_h), (xg_a, sot_a)])

    features = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    return pd.concat([ordered, features], axis=1)


def is_finished(frame: pd.DataFrame) -> pd.Series:
    return frame["status"].isin(FINISHED_STATUSES) & frame["home_goals"].notna()


def outcome_label(frame: pd.DataFrame) -> pd.Series:
    """'H' victoria local, 'D' empate, 'A' victoria visitante."""
    diff = frame["home_goals"] - frame["away_goals"]
    return pd.Series(np.select([diff > 0, diff == 0], ["H", "D"], "A"), index=frame.index)
