"""Persistencia en SQLite. Cada carga reemplaza los datos de su (liga, temporada)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from futbol_ml import config

MATCHES_TABLE = "matches"
PLAYERS_TABLE = "player_seasons"
REFERENCE_TABLES = ("stadiums", "team_venues", "match_venues")
ODDS_TABLE = "odds_snapshots"
TEAM_STATS_TABLE = "team_season_stats"
MATCH_STATS_TABLE = "match_stats"  # ESPN: tiros, córners, tarjetas y xG por partido
SHOTS_TABLE = "shots"              # ESPN: un tiro por fila, con su xG
# Columnas de match_stats que load_matches añade a cada partido (NaN si no hay datos).
MATCH_STAT_COLUMNS = [f"{side}_{stat}" for stat in ("xg", "shots", "sot", "corners") for side in ("home", "away")]


def _connect(db_path: Path | None) -> sqlite3.Connection:
    db_path = db_path or config.DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_path)


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def replace_league_season(frame: pd.DataFrame, table: str, db_path: Path | None = None) -> int:
    """Borra los registros de cada (league_id, season) presente en `frame` y los reinserta."""
    if frame.empty:
        return 0
    keys = frame[["league_id", "season"]].drop_duplicates().itertuples(index=False)
    with _connect(db_path) as conn:
        if _table_exists(conn, table):
            for league_id, season in keys:
                conn.execute(
                    f"DELETE FROM {table} WHERE league_id=? AND season=?",
                    (int(league_id), int(season)),
                )
        to_store = frame.assign(date=frame["date"].astype(str)) if "date" in frame else frame
        to_store.to_sql(table, conn, if_exists="append", index=False)
    return len(frame)


def load_matches(db_path: Path | None = None) -> pd.DataFrame:
    with _connect(db_path) as conn:
        if not _table_exists(conn, MATCHES_TABLE):
            raise FileNotFoundError("No hay partidos guardados. Ejecuta `futbol-ml ingest` o `futbol-ml demo`.")
        frame = pd.read_sql(f"SELECT * FROM {MATCHES_TABLE}", conn)
        stats = (pd.read_sql(f"SELECT fixture_id, league_id, {', '.join(MATCH_STAT_COLUMNS)} FROM {MATCH_STATS_TABLE}",
                             conn) if _table_exists(conn, MATCH_STATS_TABLE) else None)
    frame = frame.assign(date=pd.to_datetime(frame["date"], utc=True, format="mixed"))
    if stats is None:
        return frame.assign(**{col: float("nan") for col in MATCH_STAT_COLUMNS})
    return frame.merge(stats, on=["fixture_id", "league_id"], how="left")


def load_players(db_path: Path | None = None) -> pd.DataFrame:
    with _connect(db_path) as conn:
        if not _table_exists(conn, PLAYERS_TABLE):
            raise FileNotFoundError("No hay jugadores guardados. Ejecuta `futbol-ml ingest` o `futbol-ml demo`.")
        return pd.read_sql(f"SELECT * FROM {PLAYERS_TABLE}", conn)


def load_team_stats(db_path: Path | None = None) -> pd.DataFrame:
    with _connect(db_path) as conn:
        if not _table_exists(conn, TEAM_STATS_TABLE):
            raise FileNotFoundError("No hay tarjetas por equipo guardadas. Ejecuta `futbol-ml fbref-stats`.")
        return pd.read_sql(f"SELECT * FROM {TEAM_STATS_TABLE}", conn)


def load_table(table: str, db_path: Path | None = None) -> pd.DataFrame:
    """Tabla entera; vacía si todavía no existe."""
    with _connect(db_path) as conn:
        if not _table_exists(conn, table):
            return pd.DataFrame()
        return pd.read_sql(f"SELECT * FROM {table}", conn)


def replace_table(frame: pd.DataFrame, table: str, db_path: Path | None = None) -> int:
    """Reemplaza la tabla entera (para recalcular columnas derivadas, como el xG)."""
    to_store = frame.assign(date=frame["date"].astype(str)) if "date" in frame else frame
    with _connect(db_path) as conn:
        to_store.to_sql(table, conn, if_exists="replace", index=False)
    return len(frame)


def delete_league(league_id: int, db_path: Path | None = None) -> int:
    """Borra todos los partidos y jugadores de una liga. Devuelve las filas borradas."""
    deleted = 0
    with _connect(db_path) as conn:
        for table in (MATCHES_TABLE, PLAYERS_TABLE, TEAM_STATS_TABLE, MATCH_STATS_TABLE, SHOTS_TABLE):
            if _table_exists(conn, table):
                deleted += conn.execute(f"DELETE FROM {table} WHERE league_id=?", (league_id,)).rowcount
    return deleted


def save_reference(reference, db_path: Path | None = None) -> dict[str, int]:
    """Reemplaza las tablas de estadios y sedes con los datos importados."""
    frames = dict(zip(REFERENCE_TABLES, (reference.stadiums, reference.team_venues, reference.match_venues)))
    with _connect(db_path) as conn:
        for table, frame in frames.items():
            frame.to_sql(table, conn, if_exists="replace", index=False)
    return {table: len(frame) for table, frame in frames.items()}


def load_reference(db_path: Path | None = None):
    """Devuelve ReferenceData o None si todavía no se importó nada."""
    from futbol_ml.reference import ReferenceData

    with _connect(db_path) as conn:
        if not all(_table_exists(conn, t) for t in REFERENCE_TABLES):
            return None
        return ReferenceData(*(pd.read_sql(f"SELECT * FROM {t}", conn) for t in REFERENCE_TABLES))


def _sql_value(value):
    """SQLite no entiende los tipos de numpy (guardaría un int64 como bytes)."""
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def save_odds(odds: pd.DataFrame, db_path: Path | None = None) -> int:
    """Añade una foto de cuotas. Las filas idénticas (misma cuota y misma marca de tiempo de
    la casa) se ignoran, así que ejecutar el comando seguido no duplica datos.
    Devuelve cuántas filas nuevas se guardaron."""
    if odds.empty:
        return 0
    to_store = odds.assign(
        captured_at=odds["captured_at"].astype(str), event_start=odds["event_start"].astype(str),
        fixture_id=odds["fixture_id"].astype("Int64"),
    )
    with _connect(db_path) as conn:
        conn.execute(f"""CREATE TABLE IF NOT EXISTS {ODDS_TABLE} (
            captured_at TEXT, event_id TEXT, fixture_id INTEGER, league TEXT, event_start TEXT,
            home_team TEXT, away_team TEXT, sportsbook TEXT, market TEXT, selection TEXT,
            line REAL, odds REAL, is_main_line INTEGER, source_ts TEXT)""")
        conn.execute(f"""CREATE UNIQUE INDEX IF NOT EXISTS {ODDS_TABLE}_uniq
            ON {ODDS_TABLE} (event_id, sportsbook, selection, source_ts)""")
        before = conn.execute(f"SELECT COUNT(*) FROM {ODDS_TABLE}").fetchone()[0]
        columns = list(to_store.columns)
        conn.executemany(
            f"INSERT OR IGNORE INTO {ODDS_TABLE} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})",
            [tuple(_sql_value(v) for v in row) for row in to_store.itertuples(index=False)],
        )
        return conn.execute(f"SELECT COUNT(*) FROM {ODDS_TABLE}").fetchone()[0] - before


def load_odds(db_path: Path | None = None) -> pd.DataFrame:
    with _connect(db_path) as conn:
        if not _table_exists(conn, ODDS_TABLE):
            raise FileNotFoundError("No hay cuotas guardadas. Ejecuta `futbol-ml odds-snapshot`.")
        frame = pd.read_sql(f"SELECT * FROM {ODDS_TABLE}", conn)
    return frame.assign(
        captured_at=pd.to_datetime(frame["captured_at"], utc=True, format="mixed"),
        event_start=pd.to_datetime(frame["event_start"], utc=True, format="mixed"),
    )
