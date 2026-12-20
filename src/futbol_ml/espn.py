"""Estadísticas por partido y tiros (para el xG) de la Liga BetPlay desde ESPN, con soccerdata.

ESPN publica, sin clave ni navegador, el resumen de cada partido: estadísticas del
equipo (tiros, tiros a puerta, córners, posesión, faltas, tarjetas) y el relato
jugada a jugada de Opta. Cada tiro del relato dice desde dónde se hizo ("from the
centre of the box"), con qué ("header") y cómo llegó ("with a cross", "following a
fast break"): con eso se estima el xG de cada tiro (models/xg_model.py).

Se usa el lector ESPN de soccerdata para descargar y guardar en caché
(data/cache/soccerdata/data/ESPN), pero el calendario se arma aquí: el de
soccerdata supone temporadas europeas (julio a junio) y la colombiana es el año
natural. Cada temporada son ~200 fechas y ~400 resúmenes; lo descargado no se
vuelve a pedir, salvo las fechas de los últimos días (pueden cambiar).
"""

from __future__ import annotations

import difflib
import json
import logging
import re
from datetime import date, timedelta

import pandas as pd

from futbol_ml.fbref import FBREF_LEAGUE, load_soccerdata
from futbol_ml.reference import normalize

log = logging.getLogger(__name__)

ESPN_API = "https://site.api.espn.com/apis/site/v2/sports/soccer/col.1"
RECENT_DAYS = 3        # las fechas más recientes se vuelven a descargar
MAX_DATE_GAP_DAYS = 2  # ESPN y TheSportsDB pueden diferir en un día por la hora UTC

# Nombre en ESPN (normalizado) -> nombre en TheSportsDB, solo para los que no coinciden.
TEAM_ALIASES = {
    "aguilas doradas": "Rionegro Águilas",
    "alianza fc": "Alianza de Valledupar",
    "alianza petrolera": "Alianza de Valledupar",
    "america de cali": "América de Cali",
    "boyaca chico": "Boyacá Chicó",
    "boyaca chico fc": "Boyacá Chicó",
    "cucuta deportivo": "Cúcuta Deportivo",
    "envigado fc": "Envigado",
    "fortaleza ceif": "Fortaleza FC",
    "independiente medellin": "Independiente Medellín",
    "jaguares": "Jaguares de Córdoba",
    "junior": "Atlético Junior",
    "llaneros fc": "Llaneros",
    "patriotas": "Patriotas Boyacá",
    "pereira": "Deportivo Pereira",
    "santa fe": "Independiente Santa Fe",
    "union magdalena": "Unión Magdalena",
}

# Estadística de ESPN -> columna (se guarda como home_<columna> y away_<columna>).
TEAM_STATS = {
    "totalShots": "shots",
    "shotsOnTarget": "sot",
    "wonCorners": "corners",
    "possessionPct": "possession",
    "foulsCommitted": "fouls",
    "yellowCards": "yellow",
    "redCards": "red",
    "offsides": "offsides",
    "saves": "saves",
}
SIDES = ("home", "away")
MATCH_COLUMNS = ["espn_id", "season", "date", "home_espn", "away_espn", "home_goals", "away_goals",
                 *(f"{side}_{stat}" for side in SIDES for stat in TEAM_STATS.values())]
SHOT_COLUMNS = ["espn_id", "season", "side", "minute", "zone", "body", "assist",
                "penalty", "free_kick", "goal"]

# Zona del tiro según el relato de Opta; se busca en este orden (la primera que aparezca).
ZONES = [
    ("very close range", "muy_cerca"),
    ("six yard box", "area_chica"),
    ("centre of the box", "centro_area"),
    ("side of the box", "lateral_area"),
    ("difficult angle", "angulo_dificil"),
    ("long range", "lejos"),
    ("more than 35 yards", "lejos"),
    ("more than 40 yards", "lejos"),
    ("outside the box", "fuera_area"),
]
ASSISTS = [
    ("fast break", "contraataque"),
    ("following a corner", "corner"),
    ("set piece", "balon_parado"),
    ("with a cross", "centro"),
    ("through ball", "pase_filtrado"),
]
_WOODWORK = re.compile(r"hits the (left post|right post|bar|post)")


def _reader():
    return load_soccerdata().ESPN(leagues=FBREF_LEAGUE)


def _get_json(reader, url: str, filename: str, no_cache: bool = False) -> dict:
    return json.load(reader.get(url, reader.data_dir / filename, no_cache=no_cache))


def match_days(reader, season: int) -> list[date]:
    """Días con partidos de la temporada (año natural), según el calendario de ESPN."""
    data = _get_json(reader, f"{ESPN_API}/scoreboard?dates={season}0101", f"Calendar_col.1_{season}.json",
                     no_cache=season >= date.today().year)
    days = {date.fromisoformat(day[:10]) for day in data["leagues"][0].get("calendar", [])}
    return sorted(d for d in days if d.year == season)


def fetch_season(season: int, reader=None, today: date | None = None) -> list[dict]:
    """Resúmenes de los partidos terminados de una temporada (hasta `today`)."""
    reader = reader or _reader()
    today = today or date.today()
    summaries = []
    for day in (d for d in match_days(reader, season) if d <= today):
        recent = day >= today - timedelta(days=RECENT_DAYS)
        board = _get_json(reader, f"{ESPN_API}/scoreboard?dates={day:%Y%m%d}",
                          f"Schedule_col.1_{day:%Y%m%d}.json", no_cache=recent)
        for event in board.get("events", []):
            if event["status"]["type"].get("completed"):
                summaries.append(_get_json(reader, f"{ESPN_API}/summary?event={event['id']}",
                                           f"Summary_{event['id']}.json"))
    log.info("ESPN %d: %d partidos terminados", season, len(summaries))
    return summaries


def _number(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_match(summary: dict, season: int) -> dict:
    """Una fila con marcador y estadísticas de los dos equipos."""
    competition = summary["header"]["competitions"][0]
    sides = {c["homeAway"]: c for c in competition["competitors"]}
    stats = {t["team"]["id"]: {s["name"]: s.get("displayValue") for s in t.get("statistics", [])}
             for t in summary.get("boxscore", {}).get("teams", [])}
    row = {"espn_id": int(summary["header"]["id"]), "season": season,
           "date": pd.Timestamp(competition["date"])}
    for side in SIDES:
        team = sides[side]
        row[f"{side}_espn"] = team["team"]["displayName"]
        row[f"{side}_goals"] = _number(team.get("score"))
        team_stats = stats.get(team["team"]["id"], {})
        for name, column in TEAM_STATS.items():
            row[f"{side}_{column}"] = _number(team_stats.get(name))
    return row


def _first(text: str, options: list[tuple[str, str]], default: str) -> str:
    return next((label for phrase, label in options if phrase in text), default)


def parse_shot(text: str) -> dict | None:
    """Atributos de un tiro a partir del texto de Opta; None si la jugada no es un tiro.

    Los autogoles no cuentan (no son un tiro del equipo que suma el gol).
    """
    lowered = text.lower()
    if "own goal" in lowered:
        return None
    is_goal = lowered.startswith("goal!")
    is_shot = (is_goal or lowered.startswith(("attempt ", "penalty saved", "penalty missed"))
               or bool(_WOODWORK.search(lowered)))
    if not is_shot:
        return None
    penalty = "penalty" in lowered and ("converts the penalty" in lowered or lowered.startswith("penalty"))
    # Los tiros libres fallados dicen "from outside the box ... direct free kick"; los goles,
    # solo "from a free kick": sin esta regla, la zona desconocida delataría el gol.
    free_kick = "direct free kick" in lowered or "from a free kick" in lowered
    zone = "penalti" if penalty else _first(lowered, ZONES, "fuera_area" if free_kick else "otra")
    return {
        "zone": zone,
        "body": "cabeza" if "header" in lowered else "pie",
        "assist": "ninguna" if penalty else _first(lowered, ASSISTS, "ninguna"),
        "penalty": int(penalty),
        "free_kick": int(free_kick),
        "goal": int(is_goal),
    }


def _side_by_name(summary: dict) -> dict[str, str]:
    """Nombre del equipo en el relato -> 'home'/'away' (el relato a veces usa otro nombre)."""
    competitors = summary["header"]["competitions"][0]["competitors"]
    known = {normalize(c["team"]["displayName"]): c["homeAway"] for c in competitors}
    names = {p["play"]["team"]["displayName"] for p in summary.get("commentary", [])
             if p.get("play", {}).get("team")}
    mapping = {}
    for name in names:
        key = normalize(name)
        match = key if key in known else (difflib.get_close_matches(key, list(known), n=1, cutoff=0) or [None])[0]
        if match:
            mapping[name] = known[match]
    return mapping


def parse_shots(summary: dict, season: int) -> list[dict]:
    """Tiros del relato (sin la tanda de penaltis, periodo 5)."""
    sides = _side_by_name(summary)
    shots = []
    for item in summary.get("commentary", []):
        play = item.get("play", {})
        team = play.get("team", {}).get("displayName")
        if team not in sides or play.get("period", {}).get("number", 1) > 4:
            continue
        shot = parse_shot(item.get("text", ""))
        if shot:
            minute = (item.get("time") or {}).get("value")
            shots.append({"espn_id": int(summary["header"]["id"]), "season": season, "side": sides[team],
                          "minute": round(minute / 60) if minute is not None else None, **shot})
    return shots


def tidy_season(summaries: list[dict], season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(partidos, tiros) de una temporada."""
    matches = pd.DataFrame([parse_match(s, season) for s in summaries], columns=MATCH_COLUMNS)
    shots = pd.DataFrame([shot for s in summaries for shot in parse_shots(s, season)], columns=SHOT_COLUMNS)
    return matches.drop_duplicates("espn_id"), shots


def link_fixtures(espn_matches: pd.DataFrame, db_matches: pd.DataFrame) -> pd.DataFrame:
    """Añade fixture_id (y league_id) de la base de datos: mismos equipos y fecha cercana.

    Falla si algún equipo de ESPN no se reconoce. Los partidos sin pareja (p. ej. finales
    que TheSportsDB no tiene) quedan fuera y se avisa cuántos son.
    """
    sides = [db_matches[[f"{s}_id", f"{s}_name"]].set_axis(["id", "name"], axis=1) for s in SIDES]
    by_name = {normalize(n): int(i) for i, n in pd.concat(sides).drop_duplicates().itertuples(index=False)}

    def team_id(name: str) -> int | None:
        return by_name.get(normalize(TEAM_ALIASES.get(normalize(name), name)))

    names = pd.concat([espn_matches["home_espn"], espn_matches["away_espn"]]).unique()
    unknown = sorted(n for n in names if team_id(n) is None)
    if unknown:
        raise ValueError(f"Equipos de ESPN sin equivalente en la base de datos: {unknown}. "
                         "Añádelos a TEAM_ALIASES en espn.py.")
    espn = espn_matches.assign(home_id=espn_matches["home_espn"].map(team_id),
                               away_id=espn_matches["away_espn"].map(team_id))
    db = db_matches[["fixture_id", "league_id", "date", "home_id", "away_id"]]
    joined = espn.merge(db, on=["home_id", "away_id"], suffixes=("", "_db"))
    gap = (joined["date"] - joined["date_db"]).abs()
    joined = (joined[gap <= pd.Timedelta(days=MAX_DATE_GAP_DAYS)]
              .assign(gap=gap).sort_values("gap").drop_duplicates("espn_id").drop_duplicates("fixture_id"))
    unmatched = len(espn_matches) - len(joined)
    if unmatched:
        log.warning("%d partidos de ESPN sin pareja en la base de datos (finales u otros torneos)", unmatched)
    return joined[["fixture_id", "league_id", *MATCH_COLUMNS]].sort_values("date").reset_index(drop=True)
