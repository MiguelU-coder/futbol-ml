import pandas as pd
import pytest

from futbol_ml.features.teams import team_table
from futbol_ml.thesportsdb import TheSportsDBClient, TheSportsDBError, fetch_season, parse_events


def _event(eid, date, home, away, hs, as_, status="FT", rnd="1"):
    return {"idEvent": str(eid), "strTimestamp": f"{date}T23:00:00", "dateEvent": date, "idLeague": "4497",
            "strLeague": "Colombia Categoría Primera A", "strSeason": "2026", "intRound": rnd,
            "strStatus": status, "strPostponed": "no", "idHomeTeam": str(home), "strHomeTeam": f"E{home}",
            "idAwayTeam": str(away), "strAwayTeam": f"E{away}", "intHomeScore": hs, "intAwayScore": as_}


def test_parse_events_splits_tournaments_and_pending():
    frame = parse_events([
        _event(1, "2026-02-01", 1, 2, "2", "0"),
        _event(2, "2026-09-01", 2, 1, "1", "1"),
        _event(3, "2026-11-10", 1, 3, None, None, status="NS"),
        _event(3, "2026-11-10", 1, 3, None, None, status="NS"),  # duplicado
    ])
    assert frame["round"].tolist() == ["Apertura - 1", "Finalización - 1", "Finalización - 1"]
    assert frame["status"].tolist() == ["FT", "FT", "NS"]
    assert frame["home_goals"].isna().tolist() == [False, False, True]
    assert frame["date"].dt.tz is not None


def test_live_match_with_partial_score_is_not_finished():
    frame = parse_events([_event(1, "2026-11-02", 1, 2, "1", "0", status="2H")])
    assert frame.iloc[0]["status"] == "2H" and pd.isna(frame.iloc[0]["home_goals"])


def test_team_table_filters_tournament_but_keeps_full_elo():
    matches = parse_events([
        _event(1, "2026-02-01", 1, 2, "5", "0"),
        _event(2, "2026-09-01", 2, 1, "1", "0"),
    ])
    apertura = team_table(matches, round_prefix="Apertura").set_index("equipo")
    assert apertura["pj"].tolist() == [1, 1]
    full = team_table(matches).set_index("equipo")
    assert apertura.loc["E1", "elo"] == full.loc["E1", "elo"]


class _Resp:
    def __init__(self, payload, status=200):
        self._payload, self.status_code = payload, status

    def json(self):
        return self._payload


class _Session:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params, timeout):
        self.calls.append((url, params))
        return self.responses.pop(0)


def _client(tmp_path, responses):
    session = _Session(responses)
    client = TheSportsDBClient("123", cache_dir=tmp_path, session=session, min_interval_s=0, rate_limit_wait_s=0)
    return client, session


def test_fetch_season_walks_rounds_until_two_empty(tmp_path):
    r1 = {"events": [_event(1, "2026-02-01", 1, 2, "1", "0")]}
    r2 = {"events": [_event(2, "2026-02-08", 2, 1, None, None, status="NS", rnd="2")]}
    client, session = _client(tmp_path, [_Resp(r1), _Resp(r2), _Resp({"events": None}), _Resp({"events": None})])
    frame = fetch_season(client, 4497, 2026)
    assert len(frame) == 2 and [c[1]["r"] for c in session.calls] == [1, 2, 3, 4]
    assert "/123/eventsround.php" in session.calls[0][0]


def test_only_closed_rounds_are_cached(tmp_path):
    closed = {"events": [_event(1, "2026-02-01", 1, 2, "1", "0")]}
    pending = {"events": [_event(2, "2026-11-10", 1, 2, None, None, status="NS")]}
    client, session = _client(tmp_path, [_Resp(closed), _Resp(pending), _Resp(pending)])
    client.events_round(4497, 2026, 1)
    client.events_round(4497, 2026, 1)
    client.events_round(4497, 2026, 2)
    client.events_round(4497, 2026, 2)
    assert len(session.calls) == 3  # la fecha 1 sale de caché; la 2 se vuelve a pedir


def test_retries_after_rate_limit(tmp_path):
    client, session = _client(tmp_path, [_Resp({}, 429), _Resp({"events": []})])
    assert client.events_round(4497, 2026, 1) == []
    assert len(session.calls) == 2


def test_raises_on_http_error(tmp_path):
    client, _ = _client(tmp_path, [_Resp({}, 500)])
    with pytest.raises(TheSportsDBError, match="500"):
        client.events_round(4497, 2026, 1)
