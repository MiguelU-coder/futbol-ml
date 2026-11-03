"""Convierte respuestas de API-Football en tablas planas (partidos y jugadores)."""

from __future__ import annotations

import pandas as pd

from futbol_ml.api_client import ApiFootballClient

# El plan gratuito rechaza page > 3 en /players. Por equipo, una plantilla ocupa 1-2 páginas.
FREE_PLAN_MAX_PAGES = 3

MATCH_COLUMNS = [
    "fixture_id", "date", "league_id", "league_name", "season", "round", "status",
    "home_id", "home_name", "away_id", "away_name", "home_goals", "away_goals",
]

PLAYER_COLUMNS = [
    "player_id", "name", "age", "position", "team_id", "team_name", "league_id", "season",
    "appearances", "minutes", "goals", "assists", "shots_total", "shots_on",
    "passes_key", "passes_total", "tackles", "dribbles_success", "rating",
]


def parse_fixtures(raw: list[dict]) -> pd.DataFrame:
    rows = [
        {
            "fixture_id": item["fixture"]["id"],
            "date": item["fixture"]["date"],
            "league_id": item["league"]["id"],
            "league_name": item["league"]["name"],
            "season": item["league"]["season"],
            "round": item["league"].get("round"),
            "status": item["fixture"]["status"]["short"],
            "home_id": item["teams"]["home"]["id"],
            "home_name": item["teams"]["home"]["name"],
            "away_id": item["teams"]["away"]["id"],
            "away_name": item["teams"]["away"]["name"],
            "home_goals": item["goals"]["home"],
            "away_goals": item["goals"]["away"],
        }
        for item in raw
    ]
    frame = pd.DataFrame(rows, columns=MATCH_COLUMNS)
    return frame.assign(date=pd.to_datetime(frame["date"], utc=True))


def _num(value) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_players(
    raw: list[dict], league_id: int, season: int, team_id: int | None = None
) -> pd.DataFrame:
    """Con `team_id`, descarta las filas de otros equipos del jugador (p. ej. si lo traspasaron)
    para no duplicarlas: esas filas ya llegan al consultar el otro equipo."""
    rows = []
    for item in raw:
        player = item["player"]
        for stats in item.get("statistics", []):
            # /players devuelve también estadísticas de otras competiciones del jugador.
            if (stats.get("league") or {}).get("id") != league_id:
                continue
            if team_id is not None and (stats.get("team") or {}).get("id") != team_id:
                continue
            games = stats.get("games") or {}
            goals = stats.get("goals") or {}
            shots = stats.get("shots") or {}
            passes = stats.get("passes") or {}
            rows.append({
                "player_id": player["id"],
                "name": player.get("name"),
                "age": _num(player.get("age")),
                "position": games.get("position"),
                "team_id": (stats.get("team") or {}).get("id"),
                "team_name": (stats.get("team") or {}).get("name"),
                "league_id": league_id,
                "season": season,
                "appearances": _num(games.get("appearences")),  # sic: así lo escribe la API
                "minutes": _num(games.get("minutes")),
                "goals": _num(goals.get("total")),
                "assists": _num(goals.get("assists")),
                "shots_total": _num(shots.get("total")),
                "shots_on": _num(shots.get("on")),
                "passes_key": _num(passes.get("key")),
                "passes_total": _num(passes.get("total")),
                "tackles": _num((stats.get("tackles") or {}).get("total")),
                "dribbles_success": _num((stats.get("dribbles") or {}).get("success")),
                "rating": _num(games.get("rating")),
            })
    return pd.DataFrame(rows, columns=PLAYER_COLUMNS)


def fetch_fixtures(client: ApiFootballClient, league_id: int, season: int) -> pd.DataFrame:
    payload = client.get("fixtures", {"league": league_id, "season": season})
    return parse_fixtures(payload.get("response", []))


def teams_in(matches: pd.DataFrame) -> list[int]:
    return sorted(set(matches["home_id"]).union(matches["away_id"]))


def fetch_players(
    client: ApiFootballClient, league_id: int, season: int, team_ids: list[int]
) -> pd.DataFrame:
    """Consulta /players equipo por equipo (cuesta ~1-2 peticiones por equipo).

    Si se agota la cuota a mitad, las respuestas ya descargadas quedan en caché:
    al repetir el comando otro día continúa donde se quedó sin volver a gastarlas.
    """
    frames = [
        parse_players(
            list(client.get_paginated("players", {"team": team_id, "season": season}, FREE_PLAN_MAX_PAGES)),
            league_id, season, team_id,
        )
        for team_id in team_ids
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PLAYER_COLUMNS)
