"""Tarjetas y faltas por equipo y temporada desde FBref (con la librería soccerdata).

FBref bloquea a los clientes automáticos con un CAPTCHA de Cloudflare, así que soccerdata
abre un Chromium visible; si aparece el CAPTCHA, hay que resolverlo a mano. Cada temporada
son dos páginas (tabla estándar y "misc") y quedan en caché en data/cache/soccerdata.

La liga colombiana no viene en soccerdata: se registra en su league_dict.json. FBref la
llama "Categoría Primera A" y la temporada es el año natural (Apertura + Finalización).
"""

from __future__ import annotations

import json
import os

import pandas as pd

from futbol_ml import config
from futbol_ml.reference import normalize

SOCCERDATA_DIR = config.CACHE_DIR / "soccerdata"
FBREF_LEAGUE = "COL-Primera A"
# La misma entrada sirve al lector de ESPN (espn.py), que no necesita navegador.
LEAGUE_DICT = {FBREF_LEAGUE: {
    "FBref": "Categoría Primera A", "ESPN": "col.1", "season_start": "Jan", "season_end": "Dec",
}}

# Nombre en FBref (normalizado) -> nombre en TheSportsDB, solo para los que no coinciden.
TEAM_ALIASES = {
    "aguilas doradas": "Rionegro Águilas",
    "alianza petrolera": "Alianza de Valledupar",
    "america cali": "América de Cali",
    "bucaramanga": "Atlético Bucaramanga",
    "cucuta": "Cúcuta Deportivo",
    "envigado fc": "Envigado",
    "ind. medellin": "Independiente Medellín",
    "jaguares": "Jaguares de Córdoba",
    "junior": "Atlético Junior",
    "patriotas fc": "Patriotas Boyacá",
    "pereira": "Deportivo Pereira",
    "santa fe": "Independiente Santa Fe",
    "u. magdalena": "Unión Magdalena",
}

# (tabla de FBref, columna) -> nombre en la base de datos
STAT_COLUMNS = {
    ("standard", ("Playing Time", "MP")): "pj",
    ("standard", ("Performance", "Gls")): "goles_fbref",
    ("misc", ("Performance", "CrdY")): "amarillas",
    ("misc", ("Performance", "CrdR")): "rojas",
    ("misc", ("Performance", "2CrdY")): "dobles_amarillas",
    ("misc", ("Performance", "Fls")): "faltas",
    ("misc", ("Performance", "Fld")): "faltas_recibidas",
}
TEAM_STATS_COLUMNS = ["league_id", "season", "team_id", "equipo", "equipo_fbref", *STAT_COLUMNS.values()]


def load_soccerdata():
    """Importa soccerdata con la liga colombiana registrada (lee su configuración al importar)."""
    (SOCCERDATA_DIR / "config").mkdir(parents=True, exist_ok=True)
    (SOCCERDATA_DIR / "config" / "league_dict.json").write_text(json.dumps(LEAGUE_DICT, ensure_ascii=False))
    os.environ.setdefault("SOCCERDATA_DIR", str(SOCCERDATA_DIR.resolve()))
    try:
        import soccerdata
    except ImportError as exc:
        raise RuntimeError("Falta soccerdata. Instálalo con: uv sync --group fbref") from exc
    return soccerdata


def fetch_team_seasons(seasons: list[int]) -> dict[str, pd.DataFrame]:
    """Descarga las tablas 'standard' y 'misc' de FBref (abre un navegador visible)."""
    reader = load_soccerdata().FBref(FBREF_LEAGUE, [str(s) for s in seasons])
    return {stat: reader.read_team_season_stats(stat_type=stat) for stat in ("standard", "misc")}


def tidy_team_seasons(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Una fila por equipo y temporada con las columnas de STAT_COLUMNS."""
    columns = {
        name: pd.to_numeric(tables[stat][column], errors="coerce")
        for (stat, column), name in STAT_COLUMNS.items()
    }
    frame = pd.DataFrame(columns).reset_index()
    return pd.DataFrame({
        "season": frame["season"].astype(int),
        "equipo_fbref": frame["team"],
        **{name: frame[name].astype("Int64") for name in STAT_COLUMNS.values()},
    })


def link_teams(stats: pd.DataFrame, db_matches: pd.DataFrame, league_id: int) -> pd.DataFrame:
    """Añade team_id y el nombre actual en la base de datos. Falla si algún equipo no se reconoce."""
    sides = [
        db_matches[["date", f"{side}_id", f"{side}_name"]].set_axis(["date", "team_id", "equipo"], axis=1)
        for side in ("home", "away")
    ]
    names = pd.concat(sides).sort_values("date")
    by_name = {normalize(n): int(t) for t, n in names[["team_id", "equipo"]].drop_duplicates().itertuples(index=False)}
    latest_name = names.groupby("team_id")["equipo"].last()

    targets = stats["equipo_fbref"].map(lambda n: normalize(TEAM_ALIASES.get(normalize(n), n)))
    unknown = sorted(stats.loc[~targets.isin(by_name), "equipo_fbref"].unique())
    if unknown:
        raise ValueError(
            f"Equipos de FBref sin equivalente en la base de datos: {unknown}. "
            "Añádelos a TEAM_ALIASES en fbref.py."
        )
    team_ids = targets.map(by_name)
    return stats.assign(league_id=league_id, team_id=team_ids, equipo=team_ids.map(latest_name))[TEAM_STATS_COLUMNS]
