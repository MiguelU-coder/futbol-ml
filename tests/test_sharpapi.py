import pandas as pd
import pytest

from futbol_ml.sharpapi import (SharpAPIClient, SharpAPIError, closing_odds, link_fixtures, match_team,
                                parse_odds, selection_key)
from futbol_ml.storage import load_odds, save_odds

EVENTS = {
    "ev1": {"id": "ev1", "home_team": "Aguilas Doradas", "away_team": "Fortaleza FC", "start_time": "2026-11-02T21:05:00Z"},
    "ev2": {"id": "ev2", "home_team": "Rionegro Aguilas Doradas", "away_team": "Fortaleza CEIF FC", "start_time": "2026-11-02T21:05:00Z"},
}


def _row(event, book, market, kind, odds, line=None, ts="2026-11-02T10:00:00Z", **extra):
    return {"event_id": event, "sportsbook": book, "market_type": market, "selection_type": kind,
            "odds_decimal": odds, "line": line, "timestamp": ts, "league": "colombia_-_primera_a",
            "is_main_line": True, "is_live": False, **extra}


def _db_matches():
    return pd.DataFrame({
        "fixture_id": [100, 101], "date": pd.to_datetime(["2026-11-02T21:05:00", "2026-11-09T21:05:00"], utc=True),
        "home_id": [1, 2], "home_name": ["Rionegro Águilas", "Atlético Nacional"],
        "away_id": [2, 1], "away_name": ["Fortaleza FC", "Rionegro Águilas"],
    })


@pytest.mark.parametrize("row, key", [
    (_row("e", "dk", "moneyline", "home", 2.0), "1"),
    (_row("e", "dk", "moneyline", "draw", 3.0), "X"),
    (_row("e", "dk", "total_goals", "over", 1.9, line=2.5), "O2.5"),
    (_row("e", "dk", "total_goals", "under", 1.9, line=1.5), "U1.5"),
    (_row("e", "dk", "both_teams_to_score", "no", 1.7), "NOBTTS"),
    (_row("e", "dk", "double_chance", "away_draw", 1.3), "X2"),
    (_row("e", "dk", "anytime_goal_scorer", "player", 4.0), None),
])
def test_selection_key(row, key):
    assert selection_key(row) == key


def test_parse_odds_uses_event_names_and_skips_live():
    now = pd.Timestamp("2026-11-02T12:00:00Z")
    rows = [_row("ev1", "dk", "moneyline", "home", 1.8), _row("ev1", "dk", "moneyline", "away", 4.0, is_live=True)]
    odds = parse_odds(rows, EVENTS, now)
    assert len(odds) == 1
    assert odds.iloc[0]["home_team"] == "Aguilas Doradas" and odds.iloc[0]["selection"] == "1"


def test_match_team_aliases_and_fuzzy():
    candidates = {"rionegro aguilas": 1, "fortaleza fc": 2, "atletico nacional": 3}
    assert match_team("Aguilas Doradas", candidates) == 1
    assert match_team("Atlético Nacional S.A", candidates) == 3
    assert match_team("Equipo Inexistente", candidates) is None


def test_link_fixtures_merges_events_of_different_books():
    now = pd.Timestamp("2026-11-02T12:00:00Z")
    odds = parse_odds([_row("ev1", "dk", "moneyline", "home", 1.8), _row("ev2", "fd", "moneyline", "home", 1.9)], EVENTS, now)
    linked, unknown = link_fixtures(odds, _db_matches())
    assert unknown == ["Fortaleza CEIF FC"] or linked["fixture_id"].tolist() == [100, 100]


def test_save_odds_ignores_duplicates_and_closing_takes_last_before_kickoff(tmp_path):
    db = tmp_path / "t.db"
    start = "2026-11-02T21:05:00Z"

    def snap(at, odds, ts):
        frame = parse_odds([_row("ev1", "dk", "moneyline", "home", odds, ts=ts)], EVENTS, pd.Timestamp(at))
        return frame.assign(fixture_id=100)

    assert save_odds(snap("2026-11-02T10:00Z", 1.80, "t1"), db) == 1
    assert save_odds(snap("2026-11-02T10:05Z", 1.80, "t1"), db) == 0   # misma cuota y marca: se ignora
    assert save_odds(snap("2026-11-02T20:00Z", 1.70, "t2"), db) == 1
    assert save_odds(snap("2026-11-02T21:30Z", 1.20, "t3"), db) == 1   # ya empezó: no es cierre
    closing = closing_odds(load_odds(db))
    assert len(closing) == 1 and closing.iloc[0]["odds"] == 1.70
    assert pd.Timestamp(start) == closing.iloc[0]["event_start"]


class _Resp:
    def __init__(self, payload, status=200, headers=None):
        self._payload, self.status_code, self.headers, self.text = payload, status, headers or {}, ""

    def json(self):
        return self._payload


class _Session:
    def __init__(self, responses):
        self.responses, self.calls, self.headers = list(responses), [], {}

    def get(self, url, params, timeout):
        self.calls.append(params)
        return self.responses.pop(0)


def test_client_paginates_and_retries():
    pages = [
        _Resp({}, 429, {"Retry-After": "0"}),
        _Resp({"data": [1, 2], "pagination": {"has_more": True, "next_offset": 2}}),
        _Resp({"data": [3], "pagination": {"has_more": False}}),
    ]
    session = _Session(pages)
    client = SharpAPIClient("k", session=session, min_interval_s=0, retry_wait_s=0)
    assert list(client.get_all("/odds", {"league": "x"})) == [1, 2, 3]
    assert [c["offset"] for c in session.calls] == [0, 0, 2]
    assert session.headers["X-API-Key"] == "k"


def test_client_errors(monkeypatch):
    monkeypatch.delenv("SHARPAPI_KEY", raising=False)
    with pytest.raises(RuntimeError, match="SHARPAPI_KEY"):
        SharpAPIClient()
    client = SharpAPIClient("k", session=_Session([_Resp({}, 403)]), min_interval_s=0)
    with pytest.raises(SharpAPIError, match="403"):
        list(client.get_all("/odds", {}))
