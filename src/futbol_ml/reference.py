"""Importa los datasets propios de equipos, estadios y partidos (CSV con ';', Windows-1252).

Los IDs del dataset no son los de TheSportsDB: los equipos se traducen por nombre
(con alias para los que difieren) y los partidos se emparejan por local, visitante
y fecha. Así cada partido de la base de datos puede saber en qué estadio se jugó.
"""

from __future__ import annotations

import logging
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

CSV_OPTIONS = {"sep": ";", "encoding": "cp1252"}
EXCEL_EPOCH = "1899-12-30"
MAX_DATE_GAP_DAYS = 3  # el dataset usa fecha local; TheSportsDB, UTC

TEAM_COLUMNS = {"team_id", "team_name", "stadium_id"}
STADIUM_COLUMNS = {"stadium_id", "stadium_name", "city", "latitude", "longitude", "capacity"}
MATCH_COLUMNS = {"date", "home_team_id", "away_team_id", "home_goals", "away_goals", "stadium_id", "home_advantage"}

# Nombre del dataset (normalizado) -> nombre en TheSportsDB, solo para los que no coinciden.
# "Alianza Petrolera" es el mismo club que se trasladó a Valledupar: TheSportsDB lo llama
# "Alianza Petrolera F.C." en 2023 y "Alianza de Valledupar" desde 2024, con el mismo ID.
TEAM_ALIASES = {
    "aguilas doradas rionegro": "Rionegro Águilas",
    "alianza petrolera": "Alianza de Valledupar",
    "boyaca chico f.c.": "Boyacá Chicó",
    "club llaneros": "Llaneros",
    "deportivo independiente medellin": "Independiente Medellín",
    "fortaleza ceif": "Fortaleza FC",
    "junior de barranquilla": "Atlético Junior",
    "millonarios f.c.": "Millonarios",
}


def normalize(name: str) -> str:
    """Minúsculas, sin tildes ni espacios raros: 'Atlético Nacional' -> 'atletico nacional'."""
    plain = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return " ".join(plain.lower().split())


@dataclass(frozen=True)
class ReferenceData:
    stadiums: pd.DataFrame      # stadium_id, stadium_name, city, latitude, longitude, capacity
    team_venues: pd.DataFrame   # team_id (de la base de datos), team_name, home_stadium_id
    match_venues: pd.DataFrame  # fixture_id, stadium_id, neutral


def _read_csv(path: Path, required: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No encuentro {path}")
    frame = pd.read_csv(path, **CSV_OPTIONS)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: faltan columnas {sorted(missing)}")
    text_cols = frame.select_dtypes(include=["object", "string"]).columns
    # Limpia espacios duros y comillas tipográficas que trae la exportación desde Excel.
    cleaned = {
        col: frame[col].str.replace("\xa0", " ").str.replace("“", "").str.replace("”", "").str.strip()
        for col in text_cols
    }
    return frame.assign(**cleaned)


def map_teams(teams: pd.DataFrame, db_teams: pd.DataFrame) -> dict[int, int]:
    """ID de equipo del dataset -> ID en la base de datos. Falla si alguno no se reconoce."""
    by_name = {normalize(name): team_id for team_id, name in db_teams.itertuples(index=False)}
    mapping, unknown = {}, []
    for row in teams.itertuples(index=False):
        key = normalize(row.team_name)
        target = normalize(TEAM_ALIASES.get(key, row.team_name))
        if target in by_name:
            mapping[int(row.team_id)] = int(by_name[target])
        else:
            unknown.append(row.team_name)
    if unknown:
        raise ValueError(
            f"Equipos del dataset sin equivalente en la base de datos: {unknown}. "
            "Añádelos a TEAM_ALIASES en reference.py."
        )
    return mapping


def match_fixtures(matches: pd.DataFrame, db_matches: pd.DataFrame, team_map: dict[int, int]) -> pd.DataFrame:
    """Empareja cada partido del dataset con su fixture por local, visitante y fecha cercana."""
    dataset = matches.assign(
        home_id=matches["home_team_id"].map(team_map),
        away_id=matches["away_team_id"].map(team_map),
        day=pd.to_datetime(matches["date"], unit="D", origin=EXCEL_EPOCH),
    )
    db = db_matches.assign(day_db=db_matches["date"].dt.tz_convert(None).dt.normalize())
    joined = dataset.merge(db, on=["home_id", "away_id"], suffixes=("", "_db"))
    joined = joined.assign(gap=(joined["day"] - joined["day_db"]).dt.days.abs())
    joined = joined[joined["gap"] <= MAX_DATE_GAP_DAYS].sort_values("gap")
    joined = joined.drop_duplicates(subset=["home_id", "away_id", "day"])

    unmatched = len(dataset) - len(joined)
    if unmatched:
        log.warning("%d partidos del dataset no tienen pareja en la base de datos", unmatched)
    finished = joined[joined["home_goals_db"].notna()]
    disagree = finished[
        (finished["home_goals"] != finished["home_goals_db"]) | (finished["away_goals"] != finished["away_goals_db"])
    ]
    if not disagree.empty:
        log.warning("%d partidos con marcador distinto entre el dataset y la base de datos", len(disagree))
    return pd.DataFrame({
        "fixture_id": joined["fixture_id"].astype(int),
        "stadium_id": joined["stadium_id"].astype(int),
        "neutral": (~joined["home_advantage"].astype(bool)).astype(int),
    })


def load_reference(data_dir: Path, db_matches: pd.DataFrame) -> ReferenceData:
    """Lee teams.csv, stadiums.csv y matches.csv de `data_dir` y los enlaza con `db_matches`."""
    teams = _read_csv(data_dir / "teams.csv", TEAM_COLUMNS)
    stadiums = _read_csv(data_dir / "stadiums.csv", STADIUM_COLUMNS)
    db_teams = pd.concat([
        db_matches[["home_id", "home_name"]].set_axis(["id", "name"], axis=1),
        db_matches[["away_id", "away_name"]].set_axis(["id", "name"], axis=1),
    ]).drop_duplicates()  # un equipo puede tener varios nombres (p. ej. "Envigado" y "Envigado F.C.")
    team_map = map_teams(teams, db_teams)

    unknown_stadiums = set(teams["stadium_id"]) - set(stadiums["stadium_id"])
    if unknown_stadiums:
        raise ValueError(f"teams.csv usa estadios que no están en stadiums.csv: {sorted(unknown_stadiums)}")
    team_venues = pd.DataFrame({
        "team_id": teams["team_id"].map(team_map).astype(int),
        "team_name": teams["team_name"],
        "home_stadium_id": teams["stadium_id"].astype(int),
    })

    matches_path = data_dir / "matches.csv"
    match_venues = (
        match_fixtures(_read_csv(matches_path, MATCH_COLUMNS), db_matches, team_map)
        if matches_path.exists()
        else pd.DataFrame(columns=["fixture_id", "stadium_id", "neutral"])
    )
    columns = ["stadium_id", "stadium_name", "city", "latitude", "longitude", "capacity"]
    return ReferenceData(stadiums[columns], team_venues, match_venues)
