"""Estadísticas por 90 minutos y pares (temporada actual -> siguiente) para jugadores."""

from __future__ import annotations

import numpy as np
import pandas as pd

COUNT_COLUMNS = [
    "appearances", "minutes", "goals", "assists", "shots_total", "shots_on",
    "passes_key", "passes_total", "tackles", "dribbles_success",
]
PER90_SOURCES = ["goals", "assists", "shots_total", "shots_on", "passes_key", "tackles", "dribbles_success"]
POSITIONS = ["Goalkeeper", "Defender", "Midfielder", "Attacker"]

FEATURE_COLUMNS = (
    [f"{col}_p90" for col in PER90_SOURCES]
    + ["ga_p90", "shot_accuracy", "minutes", "minutes_share", "age", "rating"]
    + [f"pos_{p.lower()}" for p in POSITIONS]
)
TARGET_COLUMN = "next_ga_p90"


def aggregate_player_seasons(players: pd.DataFrame) -> pd.DataFrame:
    """Une las filas de un jugador que jugó en varios equipos la misma temporada/liga."""
    keyed = players.assign(
        _rating_x_min=players["rating"].fillna(0) * players["minutes"].fillna(0),
        _rated_min=players["minutes"].where(players["rating"].notna(), 0).fillna(0),
    )
    grouped = keyed.groupby(["player_id", "league_id", "season"], as_index=False)
    summed = grouped[COUNT_COLUMNS + ["_rating_x_min", "_rated_min"]].sum(min_count=1)
    meta = grouped.agg(
        name=("name", "first"), age=("age", "max"), position=("position", "first"),
        team_name=("team_name", "last"),
    )
    merged = meta.merge(summed, on=["player_id", "league_id", "season"])
    rating = merged["_rating_x_min"] / merged["_rated_min"].replace(0, np.nan)
    return merged.assign(rating=rating).drop(columns=["_rating_x_min", "_rated_min"])


def add_per90(seasons: pd.DataFrame) -> pd.DataFrame:
    minutes = seasons["minutes"].replace(0, np.nan)
    per90 = {f"{col}_p90": seasons[col].fillna(0) * 90 / minutes for col in PER90_SOURCES}
    max_minutes = seasons.groupby(["league_id", "season"])["minutes"].transform("max")
    positions = {f"pos_{p.lower()}": (seasons["position"] == p).astype(int) for p in POSITIONS}
    return seasons.assign(
        **per90,
        ga_p90=(seasons["goals"].fillna(0) + seasons["assists"].fillna(0)) * 90 / minutes,
        shot_accuracy=seasons["shots_on"] / seasons["shots_total"].replace(0, np.nan),
        minutes_share=seasons["minutes"] / max_minutes,
        **positions,
    )


def build_player_features(players: pd.DataFrame) -> pd.DataFrame:
    return add_per90(aggregate_player_seasons(players))


def build_training_pairs(features: pd.DataFrame, min_minutes: int) -> pd.DataFrame:
    """Empareja la temporada t de cada jugador con su G+A por 90 en la temporada t+1 (misma liga)."""
    eligible = features[features["minutes"] >= min_minutes]
    nxt = eligible[["player_id", "league_id", "season", "ga_p90"]].rename(
        columns={"ga_p90": TARGET_COLUMN, "season": "next_season"}
    )
    current = eligible.assign(next_season=eligible["season"] + 1)
    return current.merge(nxt, on=["player_id", "league_id", "next_season"], how="inner")
