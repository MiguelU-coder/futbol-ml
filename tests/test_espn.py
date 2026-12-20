import pandas as pd
import pytest

from futbol_ml import cli as cli_module, config, espn, storage
from futbol_ml.models import xg_model


def _play(text, team, period=1, seconds=600):
    return {"text": text, "time": {"value": seconds},
            "play": {"team": {"displayName": team}, "period": {"number": period}}}


def _summary(espn_id=1, when="2026-03-01T20:00Z", home="Junior", away="Fortaleza CEIF", score=("1", "0")):
    """Resumen con la forma del de ESPN (solo los campos que se usan)."""
    return {
        "header": {"id": str(espn_id), "competitions": [{"date": when, "competitors": [
            {"homeAway": "home", "score": score[0], "team": {"id": "10", "displayName": home}},
            {"homeAway": "away", "score": score[1], "team": {"id": "20", "displayName": away}},
        ]}]},
        "boxscore": {"teams": [
            {"team": {"id": "10"}, "statistics": [{"name": "totalShots", "displayValue": "11"},
                                                  {"name": "shotsOnTarget", "displayValue": "3"},
                                                  {"name": "wonCorners", "displayValue": "5"}]},
            {"team": {"id": "20"}, "statistics": [{"name": "totalShots", "displayValue": "7"},
                                                  {"name": "shotsOnTarget", "displayValue": "0"}]},
        ]},
        "commentary": [
            _play(f"Goal! {home} 1, Fortaleza FC 0. A (Junior) left footed shot from outside the box.", home),
            # El relato llama "Fortaleza FC" al equipo, pero la jugada trae el nombre del encabezado
            _play("Attempt missed. B (Fortaleza FC) header from the centre of the box is close. "
                  "Assisted by C with a cross.", away),
            _play("Own Goal by D, Fortaleza FC. Junior 2, Fortaleza FC 0.", away),
            _play("Foul by E (Junior).", home),
            _play("Penalty saved! F (Junior) fails to capitalise.", home, period=5),  # tanda: no cuenta
        ],
    }


@pytest.mark.parametrize("text, expected", [
    ("Attempt saved. X (T) right footed shot from the centre of the box is saved.",
     {"zone": "centro_area", "body": "pie", "assist": "ninguna", "penalty": 0, "goal": 0}),
    ("Attempt missed. X (T) header from very close range misses. Assisted by Y with a cross.",
     {"zone": "muy_cerca", "body": "cabeza", "assist": "centro", "goal": 0}),
    ("Goal! A 2, B 0. X (A) converts the penalty with a right footed shot to the top right corner.",
     {"zone": "penalti", "penalty": 1, "goal": 1}),
    ("Penalty missed! Still 0-0. X (T) right footed shot is too high.", {"zone": "penalti", "penalty": 1, "goal": 0}),
    ("Attempt blocked. X (T) left footed shot from outside the box is blocked. Assisted by Y following a fast break.",
     {"zone": "fuera_area", "assist": "contraataque"}),
    ("X (T) hits the left post with a right footed shot from the left side of the box.",
     {"zone": "lateral_area", "goal": 0}),
    ("Attempt saved. X (T) right footed shot from outside the box is saved from a direct free kick.",
     {"free_kick": 1}),
    ("Goal! A 1, B 0. X (A) from a free kick with a right footed shot to the top right corner.",
     {"zone": "fuera_area", "free_kick": 1, "goal": 1}),
])
def test_parse_shot_reads_opta_text(text, expected):
    shot = espn.parse_shot(text)
    assert {k: shot[k] for k in expected} == expected


@pytest.mark.parametrize("text", ["Foul by X (T).", "Own Goal by X, T. A 1, B 0.", "Corner, T. Conceded by X."])
def test_parse_shot_ignores_non_shots_and_own_goals(text):
    assert espn.parse_shot(text) is None


def test_tidy_season_builds_matches_and_shots():
    matches, shots = espn.tidy_season([_summary()], 2026)
    row = matches.iloc[0]
    assert (row["home_espn"], row["home_goals"], row["home_shots"], row["home_sot"], row["away_sot"]) == \
        ("Junior", 1, 11, 3, 0)
    assert pd.isna(row["away_corners"])
    # gol del local + cabezazo del visitante; ni la falta, ni el autogol, ni la tanda de penaltis
    assert shots[["side", "goal", "zone"]].values.tolist() == [["home", 1, "fuera_area"], ["away", 0, "centro_area"]]


def _db_matches():
    return pd.DataFrame({
        "fixture_id": [100, 101], "league_id": [4497, 4497],
        "date": pd.to_datetime(["2026-03-01 21:00", "2026-03-08 20:00"], utc=True), "season": [2026, 2026],
        "round": ["1", "2"], "status": ["FT", "FT"],
        "home_id": [10, 20], "home_name": ["Atlético Junior", "Fortaleza FC"],
        "away_id": [20, 10], "away_name": ["Fortaleza FC", "Atlético Junior"],
        "home_goals": [1, 0], "away_goals": [0, 0],
    })


def test_link_fixtures_uses_aliases_and_date():
    matches, _ = espn.tidy_season([_summary(), _summary(2, "2026-05-01T20:00Z")], 2026)
    linked = espn.link_fixtures(matches, _db_matches())
    assert linked[["espn_id", "fixture_id"]].values.tolist() == [[1, 100]]  # el 2 no tiene pareja cercana


def test_link_fixtures_fails_on_unknown_team():
    matches, _ = espn.tidy_season([_summary(home="Equipo Fantasma")], 2026)
    with pytest.raises(ValueError, match="Equipo Fantasma"):
        espn.link_fixtures(matches, _db_matches())


def test_espn_stats_command_stores_stats_and_xg(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "futbol.db")
    storage.replace_league_season(_db_matches(), storage.MATCHES_TABLE)
    monkeypatch.setattr(espn, "fetch_season", lambda season: [_summary()])
    monkeypatch.setattr(xg_model, "MIN_TRAIN_SHOTS", 1)

    for _ in range(2):  # repetir no duplica filas
        assert cli_module.main(["espn-stats", "--seasons", "2026"]) == 0
    assert len(storage.load_table(storage.SHOTS_TABLE)) == 2
    loaded = storage.load_matches().set_index("fixture_id")
    assert loaded.loc[100, "home_sot"] == 3
    assert 0 < loaded.loc[100, "home_xg"] < 1 and 0 < loaded.loc[100, "away_xg"] < 1
    assert pd.isna(loaded.loc[101, "home_xg"])  # partido sin estadísticas
    assert "xG por temporada" in capsys.readouterr().out
