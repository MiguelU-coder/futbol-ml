import json

import pytest

from futbol_ml.api_client import ApiFootballClient, ApiFootballError
from futbol_ml.ingest import parse_fixtures, parse_players
from futbol_ml.storage import load_matches, replace_league_season

FIXTURE = {
    "fixture": {"id": 10, "date": "2024-05-01T20:00:00+00:00", "status": {"short": "FT"}},
    "league": {"id": 239, "name": "Primera A", "season": 2024, "round": "Apertura - 1"},
    "teams": {"home": {"id": 1, "name": "Millonarios"}, "away": {"id": 2, "name": "Nacional"}},
    "goals": {"home": 2, "away": 1},
}
PLAYER = {
    "player": {"id": 7, "name": "Jugador", "age": 24},
    "statistics": [
        {"team": {"id": 1, "name": "Millonarios"}, "league": {"id": 239},
         "games": {"appearences": 15, "minutes": 1200, "position": "Attacker", "rating": "7.15"},
         "goals": {"total": 6, "assists": None}, "shots": {"total": 30, "on": 14},
         "passes": {"key": 12, "total": 300}, "tackles": {"total": 5}, "dribbles": {"success": 9}},
        {"team": {"id": 1, "name": "Millonarios"}, "league": {"id": 13},
         "games": {"minutes": 270}, "goals": {}},
    ],
}


def test_parse_fixtures():
    frame = parse_fixtures([FIXTURE])
    assert frame.iloc[0]["home_name"] == "Millonarios"
    assert frame.iloc[0]["home_goals"] == 2


def test_parse_players_keeps_only_requested_league():
    frame = parse_players([PLAYER], league_id=239, season=2024)
    assert len(frame) == 1
    assert frame.iloc[0]["rating"] == pytest.approx(7.15)
    assert frame.iloc[0]["assists"] is None or frame["assists"].isna().iloc[0]


def test_storage_replaces_same_league_season(tmp_path):
    db = tmp_path / "t.db"
    frame = parse_fixtures([FIXTURE])
    replace_league_season(frame, "matches", db)
    replace_league_season(frame, "matches", db)
    assert len(load_matches(db)) == 1


class _FakeResponse:
    def __init__(self, payload, status=200):
        self._payload, self.status_code = payload, status

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, responses):
        self.headers, self.calls, self._responses = {}, 0, list(responses)

    def get(self, url, params, timeout):
        self.calls += 1
        return self._responses.pop(0)


def test_client_caches_responses(tmp_path):
    session = _FakeSession([_FakeResponse({"errors": [], "response": [1]})])
    client = ApiFootballClient("k", cache_dir=tmp_path, session=session, min_interval_s=0)
    assert client.get("fixtures", {"league": 239})["response"] == [1]
    assert client.get("fixtures", {"league": 239})["response"] == [1]
    assert session.calls == 1


def test_client_raises_on_api_errors(tmp_path):
    session = _FakeSession([_FakeResponse({"errors": {"token": "invalid"}, "response": []})])
    client = ApiFootballClient("k", cache_dir=tmp_path, session=session, min_interval_s=0)
    with pytest.raises(ApiFootballError, match="token"):
        client.get("fixtures", {})


def test_client_paginates(tmp_path):
    pages = [_FakeResponse({"errors": [], "response": [i], "paging": {"current": i, "total": 2}}) for i in (1, 2)]
    client = ApiFootballClient("k", cache_dir=tmp_path, session=_FakeSession(pages), min_interval_s=0)
    assert list(client.get_paginated("players", {"league": 239})) == [1, 2]


def test_client_stops_at_max_pages(tmp_path):
    pages = [_FakeResponse({"errors": [], "response": [i], "paging": {"current": i, "total": 5}}) for i in (1, 2, 3)]
    session = _FakeSession(pages)
    client = ApiFootballClient("k", cache_dir=tmp_path, session=session, min_interval_s=0)
    assert list(client.get_paginated("players", {"team": 1}, max_pages=3)) == [1, 2, 3]
    assert session.calls == 3


def test_parse_players_filters_by_team():
    transferred = {**PLAYER, "statistics": [
        {**PLAYER["statistics"][0]},
        {**PLAYER["statistics"][0], "team": {"id": 99, "name": "Otro"}},
    ]}
    assert len(parse_players([transferred], league_id=239, season=2024)) == 2
    frame = parse_players([transferred], league_id=239, season=2024, team_id=1)
    assert frame["team_id"].tolist() == [1]


class _StubClient:
    def __init__(self):
        self.requests = []

    def get_paginated(self, endpoint, params, max_pages=None):
        self.requests.append(params)
        player = {"player": {"id": params["team"], "name": "P"}, "statistics": [
            {**PLAYER["statistics"][0], "team": {"id": params["team"], "name": "T"}}]}
        return iter([player])


def test_fetch_players_queries_each_team():
    from futbol_ml.ingest import fetch_players, teams_in

    matches = parse_fixtures([FIXTURE])
    client = _StubClient()
    frame = fetch_players(client, league_id=239, season=2024, team_ids=teams_in(matches))
    assert [r["team"] for r in client.requests] == [1, 2]
    assert all(r["season"] == 2024 and "league" not in r for r in client.requests)
    assert sorted(frame["team_id"]) == [1, 2]
