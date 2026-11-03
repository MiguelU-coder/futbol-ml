"""Fuente TheSportsDB (v1): partidos de la Liga BetPlay descargados fecha por fecha.

Con la clave gratuita, `eventsseason.php` solo devuelve 15 partidos, pero
`eventsround.php` devuelve la fecha completa. En Colombia cada número de fecha
trae los partidos del Apertura (primer semestre) y del Finalización (segundo).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from futbol_ml.config import CACHE_DIR, FINISHED_STATUSES
from futbol_ml.ingest import MATCH_COLUMNS

BASE_URL = "https://www.thesportsdb.com/api/v1/json"
KEY_ENV = "THESPORTSDB_KEY"
FREE_KEY = "123"
REQUEST_TIMEOUT_S = 30
# La documentación dice 30 peticiones/minuto, pero en la práctica corta antes;
# con ~17/minuto se evitan las esperas de un minuto.
MIN_SECONDS_BETWEEN_CALLS = 3.5
RATE_LIMIT_WAIT_S = 61
MAX_RETRIES = 3
MAX_ROUND = 30
EMPTY_ROUNDS_TO_STOP = 2
FINISHED_LABELS = FINISHED_STATUSES | {"Match Finished"}
FIRST_HALF_LAST_MONTH = 6

log = logging.getLogger(__name__)


class TheSportsDBError(RuntimeError):
    pass


class TheSportsDBClient:
    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path = CACHE_DIR / "thesportsdb",
        session: requests.Session | None = None,
        min_interval_s: float = MIN_SECONDS_BETWEEN_CALLS,
        rate_limit_wait_s: float = RATE_LIMIT_WAIT_S,
    ) -> None:
        self._key = api_key or os.environ.get(KEY_ENV, "").strip() or FREE_KEY
        self._session = session or requests.Session()
        self._cache_dir = cache_dir
        self._min_interval_s = min_interval_s
        self._rate_limit_wait_s = rate_limit_wait_s
        self._last_call = 0.0

    def events_round(self, league_id: int, season: int, round_number: int) -> list[dict]:
        params = {"id": league_id, "r": round_number, "s": season}
        cache_file = self._cache_path("eventsround", params)
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        events = self._request("eventsround.php", params).get("events") or []
        # Solo se guarda en caché una fecha cerrada: si quedan partidos pendientes
        # hay que volver a pedirla para recibir los resultados nuevos.
        if events and all(_is_finished(e) for e in events):
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(events), encoding="utf-8")
        return events

    def _request(self, endpoint: str, params: dict[str, Any]) -> dict:
        url = f"{BASE_URL}/{self._key}/{endpoint}"
        for attempt in range(MAX_RETRIES + 1):
            wait = self._min_interval_s - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            try:
                response = self._session.get(url, params=params, timeout=REQUEST_TIMEOUT_S)
            except requests.RequestException as exc:
                raise TheSportsDBError(f"Error de red llamando a {endpoint}: {exc}") from exc
            finally:
                self._last_call = time.monotonic()
            if response.status_code == 429 and attempt < MAX_RETRIES:
                log.warning("TheSportsDB pidió esperar (límite de peticiones). Reintentando en %ss...", self._rate_limit_wait_s)
                time.sleep(self._rate_limit_wait_s)
                continue
            if response.status_code != 200:
                raise TheSportsDBError(f"{endpoint} respondió HTTP {response.status_code}")
            return response.json() or {}
        raise TheSportsDBError(f"{endpoint}: se superó el límite de peticiones varias veces seguidas")

    def _cache_path(self, endpoint: str, params: dict[str, Any]) -> Path:
        key = json.dumps({"endpoint": endpoint, "params": params}, sort_keys=True)
        return self._cache_dir / endpoint / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"


def _score(value: Any) -> int | None:
    return None if value in (None, "") else int(value)


def _is_finished(event: dict) -> bool:
    has_score = _score(event.get("intHomeScore")) is not None and _score(event.get("intAwayScore")) is not None
    return has_score and (event.get("strStatus") or "FT") in FINISHED_LABELS and event.get("strPostponed") != "yes"


def tournament_for(date: pd.Timestamp) -> str:
    return "Apertura" if date.month <= FIRST_HALF_LAST_MONTH else "Finalización"


def parse_events(events: list[dict]) -> pd.DataFrame:
    rows = []
    for e in events:
        date = pd.to_datetime(e.get("strTimestamp") or e["dateEvent"], utc=True)
        finished = _is_finished(e)
        rows.append({
            "fixture_id": int(e["idEvent"]),
            "date": date,
            "league_id": int(e["idLeague"]),
            "league_name": e.get("strLeague"),
            "season": int(str(e["strSeason"])[:4]),
            "round": f"{tournament_for(date)} - {e.get('intRound')}",
            "status": "FT" if finished else (e.get("strStatus") or "NS"),
            "home_id": int(e["idHomeTeam"]),
            "home_name": e.get("strHomeTeam"),
            "away_id": int(e["idAwayTeam"]),
            "away_name": e.get("strAwayTeam"),
            "home_goals": _score(e.get("intHomeScore")) if finished else None,
            "away_goals": _score(e.get("intAwayScore")) if finished else None,
        })
    frame = pd.DataFrame(rows, columns=MATCH_COLUMNS)
    return frame.drop_duplicates("fixture_id").reset_index(drop=True)


def fetch_season(client: TheSportsDBClient, league_id: int, season: int) -> pd.DataFrame:
    """Recorre las fechas 1, 2, 3... hasta encontrar varias vacías seguidas."""
    events: list[dict] = []
    empty_streak = 0
    for round_number in range(1, MAX_ROUND + 1):
        round_events = client.events_round(league_id, season, round_number)
        log.info("Temporada %s, fecha %s: %d partidos", season, round_number, len(round_events))
        empty_streak = 0 if round_events else empty_streak + 1
        if empty_streak >= EMPTY_ROUNDS_TO_STOP:
            break
        events.extend(round_events)
    return parse_events(events)
