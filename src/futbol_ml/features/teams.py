"""Tabla de rendimiento por equipo: puntos, goles, forma reciente y Elo actual."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from futbol_ml.config import MatchModelConfig
from futbol_ml.features.matches import start_of_season, elo_update, is_finished

TABLE_COLUMNS = ["equipo", "pj", "g", "e", "p", "gf", "gc", "dg", "pts", "pts_por_partido", "forma", "elo"]


def current_elo(matches: pd.DataFrame, cfg: MatchModelConfig = MatchModelConfig()) -> dict[int, float]:
    """Elo de cada equipo tras todos los partidos terminados (todas las temporadas cargadas)."""
    elo: dict[int, float] = defaultdict(lambda: cfg.elo_initial)
    seasons_played: dict[int, set] = defaultdict(set)
    finished = matches[is_finished(matches)].sort_values(["date", "fixture_id"])
    first_season = int(finished["season"].min()) if len(finished) else 0
    for m in finished.itertuples(index=False):
        for team in (m.home_id, m.away_id):
            start_of_season(elo, seasons_played, team, int(m.season), first_season, cfg)
        elo[m.home_id], elo[m.away_id] = elo_update(
            elo[m.home_id], elo[m.away_id], int(m.home_goals), int(m.away_goals), cfg
        )
    return dict(elo)


def _team_perspective(finished: pd.DataFrame) -> pd.DataFrame:
    """Una fila por equipo y partido, vista desde ese equipo."""
    home = pd.DataFrame({
        "date": finished["date"], "team_id": finished["home_id"], "equipo": finished["home_name"],
        "gf": finished["home_goals"], "gc": finished["away_goals"],
    })
    away = pd.DataFrame({
        "date": finished["date"], "team_id": finished["away_id"], "equipo": finished["away_name"],
        "gf": finished["away_goals"], "gc": finished["home_goals"],
    })
    rows = pd.concat([home, away], ignore_index=True)
    result = np.select([rows["gf"] > rows["gc"], rows["gf"] == rows["gc"]], ["G", "E"], "P")
    points = np.select([result == "G", result == "E"], [3, 1], 0)
    return rows.assign(resultado=result, pts=points).sort_values("date")


def team_table(
    matches: pd.DataFrame,
    season: int | None = None,
    form_window: int = 5,
    cfg: MatchModelConfig = MatchModelConfig(),
    round_prefix: str | None = None,
) -> pd.DataFrame:
    """Tabla de una temporada (la más reciente si `season` es None) para una liga.

    El Elo usa toda la historia cargada, no solo la temporada, porque arrastra el nivel previo.
    `round_prefix` (p. ej. "Apertura") limita la tabla a un torneo sin tocar el Elo.
    """
    elo = current_elo(matches, cfg)
    target_season = season if season is not None else int(matches["season"].max())
    in_season = matches[(matches["season"] == target_season) & is_finished(matches)]
    if round_prefix:
        in_season = in_season[in_season["round"].fillna("").str.startswith(round_prefix)]
    if in_season.empty:
        return pd.DataFrame(columns=TABLE_COLUMNS)

    rows = _team_perspective(in_season)
    grouped = rows.groupby("team_id")
    table = pd.DataFrame({
        "equipo": grouped["equipo"].last(),
        "pj": grouped.size(),
        "g": grouped["resultado"].apply(lambda r: (r == "G").sum()),
        "e": grouped["resultado"].apply(lambda r: (r == "E").sum()),
        "p": grouped["resultado"].apply(lambda r: (r == "P").sum()),
        "gf": grouped["gf"].sum().astype(int),
        "gc": grouped["gc"].sum().astype(int),
        "pts": grouped["pts"].sum(),
        "forma": grouped["resultado"].apply(lambda r: "".join(r.tail(form_window))),
    })
    table = table.assign(
        dg=table["gf"] - table["gc"],
        pts_por_partido=(table["pts"] / table["pj"]).round(2),
        elo=[round(elo.get(team_id, cfg.elo_initial)) for team_id in table.index],
    )
    ordered = table.sort_values(["pts", "dg", "gf"], ascending=False).reset_index(drop=True)
    return ordered[TABLE_COLUMNS]
