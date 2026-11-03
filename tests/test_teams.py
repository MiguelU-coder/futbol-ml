import pandas as pd

from futbol_ml.features.teams import current_elo, team_table


def _m(fid, day, season, home, away, hg, ag, status="FT"):
    return {"fixture_id": fid, "date": pd.Timestamp(f"{season}-03-{day:02d}", tz="UTC"), "season": season,
            "status": status, "home_id": home, "home_name": f"E{home}", "away_id": away,
            "away_name": f"E{away}", "home_goals": hg, "away_goals": ag}


MATCHES = pd.DataFrame([
    _m(1, 1, 2025, 1, 2, 3, 0),
    _m(2, 1, 2026, 1, 2, 2, 0),
    _m(3, 2, 2026, 2, 3, 1, 1),
    _m(4, 3, 2026, 3, 1, 2, 1),
    _m(5, 4, 2026, 1, 3, None, None, "NS"),
])


def test_table_counts_only_finished_matches_of_the_season():
    table = team_table(MATCHES).set_index("equipo")
    assert table.loc["E1", ["pj", "g", "e", "p", "gf", "gc", "pts"]].tolist() == [2, 1, 0, 1, 3, 2, 3]
    assert table.loc["E3", "pts"] == 4 and table.loc["E3", "forma"] == "EG"
    assert table["pj"].sum() == 6


def test_table_is_sorted_by_points_then_goal_difference():
    table = team_table(MATCHES)
    assert table["equipo"].tolist() == ["E3", "E1", "E2"]


def test_specific_season_and_elo_uses_full_history():
    assert team_table(MATCHES, season=2025)["pj"].tolist() == [1, 1]
    elo = current_elo(MATCHES)
    assert elo[1] > 1500 > elo[2]


def test_empty_season_returns_empty_table():
    assert team_table(MATCHES, season=2020).empty
