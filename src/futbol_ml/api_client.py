"""Cliente de API-Football v3 con caché en disco para ahorrar cuota."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Iterator

import requests

from futbol_ml.config import API_BASE_URL, CACHE_DIR

REQUEST_TIMEOUT_S = 30
MIN_SECONDS_BETWEEN_CALLS = 6.5  # el plan gratuito limita a 10 peticiones/minuto

log = logging.getLogger(__name__)


class ApiFootballError(RuntimeError):
    pass


class ApiFootballClient:
    def __init__(
        self,
        api_key: str,
        cache_dir: Path = CACHE_DIR,
        session: requests.Session | None = None,
        min_interval_s: float = MIN_SECONDS_BETWEEN_CALLS,
    ) -> None:
        self._session = session or requests.Session()
        self._session.headers.update({"x-apisports-key": api_key})
        self._cache_dir = cache_dir
        self._min_interval_s = min_interval_s
        self._last_call = 0.0

    def get(self, endpoint: str, params: dict[str, Any], use_cache: bool = True) -> dict:
        cache_file = self._cache_path(endpoint, params)
        if use_cache and cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        payload = self._request(endpoint, params)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def get_paginated(
        self, endpoint: str, params: dict[str, Any], max_pages: int | None = None
    ) -> Iterator[dict]:
        page = 1
        while True:
            payload = self.get(endpoint, {**params, "page": page})
            yield from payload.get("response", [])
            total = int((payload.get("paging") or {}).get("total", 1))
            if page >= total:
                return
            if max_pages is not None and page >= max_pages:
                log.warning("%s %s: se leyeron %d de %d páginas (límite del plan)", endpoint, params, page, total)
                return
            page += 1

    def _request(self, endpoint: str, params: dict[str, Any]) -> dict:
        wait = self._min_interval_s - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        url = f"{API_BASE_URL}/{endpoint.lstrip('/')}"
        try:
            response = self._session.get(url, params=params, timeout=REQUEST_TIMEOUT_S)
        except requests.RequestException as exc:
            raise ApiFootballError(f"Error de red llamando a {endpoint}: {exc}") from exc
        finally:
            self._last_call = time.monotonic()

        if response.status_code != 200:
            raise ApiFootballError(f"{endpoint} respondió HTTP {response.status_code}")
        payload = response.json()
        # La API devuelve errores con HTTP 200 dentro del campo "errors" (lista o dict).
        errors = payload.get("errors")
        if errors:
            raise ApiFootballError(f"{endpoint} devolvió errores: {errors}")
        return payload

    def _cache_path(self, endpoint: str, params: dict[str, Any]) -> Path:
        key = json.dumps({"endpoint": endpoint, "params": params}, sort_keys=True)
        digest = hashlib.sha256(key.encode()).hexdigest()[:24]
        return self._cache_dir / endpoint.strip("/").replace("/", "_") / f"{digest}.json"
