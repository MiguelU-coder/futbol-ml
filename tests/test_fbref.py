import pandas as pd
import pytest

from futbol_ml import cli as cli_module, config, fbref, storage


def _fbref_tables():
    """Tablas con la forma que devuelve soccerdata: índice (league, season, team) y columnas de dos niveles."""
    index = pd.MultiIndex.from_tuples(
        [("COL-Primera A", "2026", "Junior"), ("COL-Primera A", "2026", "Atlético Nacional")],
        names=["league", "season", "team"],
    )
    standard = pd.DataFrame({("Playing Time", "MP"): [40, 42], ("Performance", "Gls"): [59, 79]}, index=index)
    misc = pd.DataFrame({
        ("Performance", "CrdY"): [120, 107], ("Performance", "CrdR"): [5, 9], ("Performance", "2CrdY"): [1, 2],
        ("Performance", "Fls"): [500, 480], ("Performance", "Fld"): [510, 470],
    }, index=index)
    return {"standard": standard, "misc": misc}


def _db_matches():
    return pd.DataFrame({
        "league_id": [4497, 4497],
        "date": pd.to_datetime(["2023-02-01", "2026-03-01"], utc=True),
        "season": [2023, 2026],
        "home_id": [10, 10], "home_name": ["Junior FC", "Atlético Junior"],
        "away_id": [20, 20], "away_name": ["Atlético Nacional", "Atlético Nacional"],
    })


def test_tidy_team_seasons_flattens_columns():
    tidy = fbref.tidy_team_seasons(_fbref_tables())
    assert tidy["season"].tolist() == [2026, 2026]
    assert tidy.loc[0, ["pj", "amarillas", "rojas", "faltas"]].tolist() == [40, 120, 5, 500]


def test_link_teams_uses_aliases_and_latest_db_name():
    linked = fbref.link_teams(fbref.tidy_team_seasons(_fbref_tables()), _db_matches(), 4497)
    assert linked["team_id"].tolist() == [10, 20]
    assert linked["equipo"].tolist() == ["Atlético Junior", "Atlético Nacional"]
    assert linked.columns.tolist() == fbref.TEAM_STATS_COLUMNS


def test_link_teams_fails_on_unknown_team():
    tidy = fbref.tidy_team_seasons(_fbref_tables()).assign(equipo_fbref=["Equipo Fantasma", "Atlético Nacional"])
    with pytest.raises(ValueError, match="Equipo Fantasma"):
        fbref.link_teams(tidy, _db_matches(), 4497)


def test_fbref_stats_command_stores_and_replaces(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "futbol.db")
    storage.replace_league_season(_db_matches(), storage.MATCHES_TABLE)
    monkeypatch.setattr(fbref, "fetch_team_seasons", lambda seasons: _fbref_tables())

    for _ in range(2):  # repetir no duplica filas
        assert cli_module.main(["fbref-stats", "--seasons", "2026"]) == 0
    stats = storage.load_team_stats()
    assert len(stats) == 2 and stats["amarillas"].sum() == 227
    assert "227 amarillas" in capsys.readouterr().out


def test_load_team_stats_without_data_explains_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="fbref-stats"):
        storage.load_team_stats(tmp_path / "vacia.db")
