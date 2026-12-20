import numpy as np
import pandas as pd
import pytest

from futbol_ml.features.venues import ALTITUDE_COLUMNS, VENUE_COLUMNS, add_venue_features, haversine_km
from futbol_ml.models.match_model import MatchModel
from futbol_ml.reference import load_reference, map_teams, normalize

TEAMS = "team_id;team_name;short_name;city;stadium_id\n1;Atletico Nacional;Nacional;Medellin;1\n2;Junior de Barranquilla;Junior;Barranquilla;2\n"
STADIUMS = (
    "stadium_id;stadium_name;city;latitude;longitude;capacity\n"
    "1;Estadio Atanasio Girardot;Medellin;6.2569;-75.5903;44826\n"
    "2;Estadio Metropolitano Roberto Melendez;Barranquilla;10.9269;-74.8003;46692\n"
    "3;Estadio Romelio Martinez;Barranquilla;10.9938;-74.8070;11000\n"
)
# 46038 = 2026-01-16 en formato de fecha de Excel
MATCHES = (
    "match_id;season;date;round;home_team_id;away_team_id;home_goals;away_goals;stadium_id;home_advantage\n"
    "1;2026-1;46038;1;1;2;2;0;1;true\n"
    "2;2026-1;46045;2;2;1;1;1;3;false\n"
)


def _db_matches():
    return pd.DataFrame({
        "fixture_id": [100, 101, 102],
        "date": pd.to_datetime(["2026-01-17T00:30:00", "2026-01-23T20:00:00", "2026-11-20T20:00:00"], utc=True),
        "home_id": [10, 20, 10], "home_name": ["Atlético Nacional", "Atlético Junior", "Atlético Nacional"],
        "away_id": [20, 10, 20], "away_name": ["Atlético Junior", "Atlético Nacional", "Atlético Junior"],
        "home_goals": [2, 1, None], "away_goals": [0, 1, None],
    })


@pytest.fixture
def data_dir(tmp_path):
    for name, content in (("teams.csv", TEAMS), ("stadiums.csv", STADIUMS), ("matches.csv", MATCHES)):
        (tmp_path / name).write_bytes(content.replace("\n", "\r\n").encode("cp1252"))
    return tmp_path


def test_normalize_removes_accents_and_spacing():
    assert normalize("  Atlético\xa0Nacional ") == "atletico nacional"


def test_map_teams_uses_aliases_and_fails_on_unknown():
    db = pd.DataFrame({"id": [10, 20], "name": ["Atlético Nacional", "Atlético Junior"]})
    teams = pd.DataFrame({"team_id": [1, 2], "team_name": ["Atletico Nacional", "Junior de Barranquilla"]})
    assert map_teams(teams, db) == {1: 10, 2: 20}
    with pytest.raises(ValueError, match="Equipo Fantasma"):
        map_teams(pd.DataFrame({"team_id": [3], "team_name": ["Equipo Fantasma"]}), db)


def test_load_reference_links_matches_across_timezones(data_dir):
    ref = load_reference(data_dir, _db_matches())
    assert ref.team_venues.set_index("team_id")["home_stadium_id"].to_dict() == {10: 1, 20: 2}
    venues = ref.match_venues.set_index("fixture_id")
    assert venues.loc[100, "stadium_id"] == 1 and venues.loc[100, "neutral"] == 0  # 16 ene local = 17 ene UTC
    assert venues.loc[101, "stadium_id"] == 3 and venues.loc[101, "neutral"] == 1
    assert 102 not in venues.index


def test_missing_column_is_reported(tmp_path):
    (tmp_path / "teams.csv").write_text("team_id;team_name\n1;X\n", encoding="cp1252")
    (tmp_path / "stadiums.csv").write_bytes(STADIUMS.encode("cp1252"))
    with pytest.raises(ValueError, match="stadium_id"):
        load_reference(tmp_path, _db_matches())


def test_haversine_medellin_barranquilla():
    assert haversine_km(6.2569, -75.5903, 10.9269, -74.8003) == pytest.approx(526, abs=10)


def test_venue_features(data_dir):
    ref = load_reference(data_dir, _db_matches())
    feats = add_venue_features(_db_matches(), ref).set_index("fixture_id")
    assert feats.loc[100, "home_travel_km"] == pytest.approx(0)
    assert feats.loc[100, "away_travel_km"] == pytest.approx(526, abs=10)
    assert feats.loc[101, "neutral_venue"] == 1 and feats.loc[101, "stadium_capacity"] == 11000
    assert 0 < feats.loc[101, "home_travel_km"] < 15  # Junior en el Romelio, misma ciudad
    assert feats.loc[102, "stadium_capacity"] == 44826  # sin dato: estadio habitual del local


def test_altitude_features(data_dir):
    ref = load_reference(data_dir, _db_matches())
    feats = add_venue_features(_db_matches(), ref).set_index("fixture_id")
    assert feats.loc[100, "venue_altitude_m"] == 1495           # Nacional en Medellín
    assert feats.loc[100, "away_altitude_gain_m"] == 1495 - 18  # Junior sube desde Barranquilla
    assert feats.loc[101, "away_altitude_gain_m"] == 18 - 1495  # Nacional baja al Romelio


def test_without_reference_columns_are_empty_and_model_still_trains(matches):
    from futbol_ml.features.matches import build_match_features, is_finished

    feats = add_venue_features(build_match_features(matches), None)
    assert feats[VENUE_COLUMNS + ALTITUDE_COLUMNS].isna().all().all()
    model = MatchModel.fit(feats[is_finished(feats)])
    assert np.isfinite(model.predict(feats.head(5)).to_numpy()).all()
