"""Cuotas de SharpAPI: descarga, normalización y enlace con los partidos de la base de datos.

Cada ejecución guarda una "foto" de las cuotas. Ejecutándolo varias veces al día se
acumula la historia de cada cuota hasta el inicio del partido; la última foto antes
del pitazo inicial es la cuota de cierre, la referencia para medir el CLV.
"""

from __future__ import annotations

import difflib
import logging
import os
import time
from typing import Any, Iterator

import pandas as pd
import requests

from futbol_ml.reference import normalize

BASE_URL = "https://api.sharpapi.io/api/v1"
KEY_ENV = "SHARPAPI_KEY"
REQUEST_TIMEOUT_S = 30
MIN_SECONDS_BETWEEN_CALLS = 5.5   # plan gratuito: 12 peticiones/minuto
DEFAULT_RETRY_AFTER_S = 60
MAX_RETRIES = 3
PAGE_LIMIT = 200
MAX_KICKOFF_GAP = pd.Timedelta(hours=36)
FUZZY_CUTOFF = 0.75

LEAGUES = {"colombia": "colombia_-_primera_a", "champions": "uefa_-_champions_league"}

# market_type de SharpAPI -> cómo traducir cada selección a las claves de `value`.
MARKETS = ("moneyline", "total_goals", "both_teams_to_score", "double_chance")
_SIMPLE_SELECTIONS = {
    ("moneyline", "home"): "1", ("moneyline", "draw"): "X", ("moneyline", "away"): "2",
    ("both_teams_to_score", "yes"): "BTTS", ("both_teams_to_score", "no"): "NOBTTS",
    ("double_chance", "home_draw"): "1X", ("double_chance", "away_draw"): "X2",
    ("double_chance", "home_away"): "12",
}

# Nombres de SharpAPI (normalizados) que no se parecen lo suficiente al de TheSportsDB.
TEAM_ALIASES = {
    "aguilas doradas": "Rionegro Águilas",
    "rionegro aguilas doradas": "Rionegro Águilas",
    "alianza fc": "Alianza de Valledupar",
    "junior": "Atlético Junior",
    "junior barranquilla": "Atlético Junior",
    "dim": "Independiente Medellín",
    "santa fe": "Independiente Santa Fe",
    "chico": "Boyacá Chicó",
}

ODDS_COLUMNS = [
    "captured_at", "event_id", "fixture_id", "league", "event_start", "home_team", "away_team",
    "sportsbook", "market", "selection", "line", "odds", "is_main_line", "source_ts",
]

log = logging.getLogger(__name__)


class SharpAPIError(RuntimeError):
    pass


class SharpAPIClient:
    def __init__(
        self,
        api_key: str | None = None,
        session: requests.Session | None = None,
        min_interval_s: float = MIN_SECONDS_BETWEEN_CALLS,
        retry_wait_s: float | None = None,
    ) -> None:
        key = api_key or os.environ.get(KEY_ENV, "").strip()
        if not key:
            raise RuntimeError(f"Falta {KEY_ENV} en el .env o en el entorno.")
        self._session = session or requests.Session()
        self._session.headers.update({"X-API-Key": key})
        self._min_interval_s = min_interval_s
        self._retry_wait_s = retry_wait_s
        self._last_call = 0.0

    def get_all(self, path: str, params: dict[str, Any]) -> Iterator[dict]:
        """Recorre todas las páginas de un endpoint paginado."""
        offset = 0
        while True:
            payload = self._request(path, {**params, "limit": PAGE_LIMIT, "offset": offset})
            yield from payload.get("data", [])
            paging = payload.get("pagination") or {}
            if not paging.get("has_more"):
                return
            offset = paging["next_offset"]

    def _request(self, path: str, params: dict[str, Any]) -> dict:
        for attempt in range(MAX_RETRIES + 1):
            wait = self._min_interval_s - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            try:
                response = self._session.get(f"{BASE_URL}{path}", params=params, timeout=REQUEST_TIMEOUT_S)
            except requests.RequestException as exc:
                raise SharpAPIError(f"Error de red llamando a {path}: {exc}") from exc
            finally:
                self._last_call = time.monotonic()
            if response.status_code == 429 and attempt < MAX_RETRIES:
                retry = self._retry_wait_s
                if retry is None:
                    retry = float(response.headers.get("Retry-After") or DEFAULT_RETRY_AFTER_S)
                log.warning("SharpAPI pidió esperar (límite de peticiones). Reintentando en %ss...", retry)
                time.sleep(retry)
                continue
            if response.status_code != 200:
                raise SharpAPIError(f"{path} respondió HTTP {response.status_code}: {response.text[:200]}")
            return response.json()
        raise SharpAPIError(f"{path}: se superó el límite de peticiones varias veces seguidas")


def selection_key(row: dict) -> str | None:
    """Traduce una fila de SharpAPI a la clave de `value` (1, X, 2, O2.5, BTTS, 1X...)."""
    market, kind = row.get("market_type"), row.get("selection_type")
    if market == "total_goals" and kind in ("over", "under") and row.get("line") is not None:
        return f"{'O' if kind == 'over' else 'U'}{float(row['line'])}"
    return _SIMPLE_SELECTIONS.get((market, kind))


def parse_odds(rows: list[dict], events: dict[str, dict], captured_at: pd.Timestamp) -> pd.DataFrame:
    """Filas de /odds -> tabla normalizada. Local y visitante salen del evento (los nombres
    de cada casa varían: "Aguilas Doradas" vs "Rionegro Aguilas Doradas")."""
    parsed = []
    for row in rows:
        key = selection_key(row)
        if key is None or row.get("is_live") or row.get("odds_decimal") is None:
            continue
        event = events.get(row["event_id"], {})
        parsed.append({
            "captured_at": captured_at,
            "event_id": row["event_id"],
            "fixture_id": None,
            "league": row.get("league"),
            "event_start": pd.to_datetime(event.get("start_time") or row.get("event_start_time"), utc=True),
            "home_team": event.get("home_team") or row.get("home_team"),
            "away_team": event.get("away_team") or row.get("away_team"),
            "sportsbook": row["sportsbook"],
            "market": row["market_type"],
            "selection": key,
            "line": row.get("line"),
            "odds": float(row["odds_decimal"]),
            "is_main_line": bool(row.get("is_main_line")),
            "source_ts": row.get("timestamp"),
        })
    return pd.DataFrame(parsed, columns=ODDS_COLUMNS)


def fetch_odds(client: SharpAPIClient, league_slug: str) -> pd.DataFrame:
    """Una foto de las cuotas prepartido de una liga (1 petición de eventos + 1 por mercado)."""
    captured_at = pd.Timestamp.now(tz="UTC")
    events = {e["id"]: e for e in client.get_all("/events", {"league": league_slug})}
    rows = [row for market in MARKETS for row in client.get_all("/odds", {"league": league_slug, "market": market})]
    return parse_odds(rows, events, captured_at)


def match_team(name: str, candidates: dict[str, int]) -> int | None:
    """Nombre de SharpAPI -> ID de equipo en la base de datos (alias, exacto o parecido)."""
    key = normalize(name)
    key = normalize(TEAM_ALIASES.get(key, key))
    if key in candidates:
        return candidates[key]
    close = difflib.get_close_matches(key, list(candidates), n=1, cutoff=FUZZY_CUTOFF)
    return candidates[close[0]] if close else None


def link_fixtures(odds: pd.DataFrame, db_matches: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Rellena fixture_id buscando el partido con esos equipos y fecha cercana.

    Devuelve también los nombres de equipos que no se pudieron reconocer.
    """
    candidates = {}
    for team_id, name in pd.concat([
        db_matches[["home_id", "home_name"]].set_axis(["id", "name"], axis=1),
        db_matches[["away_id", "away_name"]].set_axis(["id", "name"], axis=1),
    ]).drop_duplicates().itertuples(index=False):
        candidates[normalize(name)] = int(team_id)

    names = pd.unique(odds[["home_team", "away_team"]].to_numpy().ravel())
    ids = {name: match_team(name, candidates) for name in names}
    unknown = sorted(name for name, team_id in ids.items() if team_id is None)

    fixtures = {}
    for event in odds.drop_duplicates("event_id").itertuples(index=False):
        home, away = ids.get(event.home_team), ids.get(event.away_team)
        if home is None or away is None:
            continue
        same = db_matches[(db_matches["home_id"] == home) & (db_matches["away_id"] == away)]
        gap = (same["date"] - event.event_start).abs()
        if not gap.empty and gap.min() <= MAX_KICKOFF_GAP:
            fixtures[event.event_id] = int(same.loc[gap.idxmin(), "fixture_id"])
    return odds.assign(fixture_id=odds["event_id"].map(fixtures)), unknown


def match_key(odds: pd.DataFrame) -> pd.Series:
    """Clave del partido: cada casa publica su propio evento para el mismo partido
    ("Fortaleza FC" en una, "Fortaleza CEIF" en otra), así que se agrupa por el
    fixture_id de la base de datos cuando está enlazado."""
    return odds["fixture_id"].astype("Int64").astype(str).where(odds["fixture_id"].notna(), odds["event_id"])


def closing_odds(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Cuota de cierre: la última foto tomada antes del inicio, por partido, casa y selección."""
    before = snapshots[snapshots["captured_at"] < snapshots["event_start"]]
    keyed = before.assign(match=match_key(before)).sort_values("captured_at")
    return keyed.groupby(["match", "sportsbook", "selection"]).tail(1).reset_index(drop=True)
