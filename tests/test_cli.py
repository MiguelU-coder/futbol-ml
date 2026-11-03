import pytest

from futbol_ml import cli as cli_module, config


@pytest.fixture
def cli(tmp_path, monkeypatch):
    # Aísla los tests del .env real del proyecto.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "futbol.db")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")
    return cli_module


def test_full_pipeline_with_demo_data(cli, capsys):
    assert cli.main(["demo"]) == 0
    assert cli.main(["train"]) == 0
    assert cli.main(["predict", "--league", "colombia", "--limit", "3"]) == 0
    assert cli.main(["teams", "--league", "colombia"]) == 0
    assert cli.main(["train", "--target", "players"]) == 0
    assert cli.main(["players", "--position", "Attacker", "--limit", "3"]) == 0
    out = capsys.readouterr().out
    assert "log_loss" in out and "p_home" in out and "pts_por_partido" in out and "projected_ga_p90" in out


def test_train_without_data_fails_cleanly(cli):
    assert cli.main(["train"]) == 1


def test_ingest_without_api_key_fails_cleanly(cli, monkeypatch):
    monkeypatch.delenv("API_FOOTBALL_KEY", raising=False)
    assert cli.main(["ingest", "--league", "champions", "--seasons", "2023"]) == 1


def test_loads_api_key_from_dotenv(cli, tmp_path, monkeypatch):
    monkeypatch.delenv("API_FOOTBALL_KEY", raising=False)
    (tmp_path / ".env").write_text("API_FOOTBALL_KEY=clave-de-prueba\n")
    assert cli.main(["demo"]) == 0
    assert config.get_api_key() == "clave-de-prueba"


def test_existing_env_var_takes_precedence_over_dotenv(cli, tmp_path, monkeypatch):
    monkeypatch.setenv("API_FOOTBALL_KEY", "desde-entorno")
    (tmp_path / ".env").write_text("API_FOOTBALL_KEY=desde-archivo\n")
    assert cli.main(["demo"]) == 0
    assert config.get_api_key() == "desde-entorno"


def test_drop_league(cli, capsys):
    assert cli.main(["demo"]) == 0
    assert cli.main(["drop-league", "--league", "2"]) == 0
    assert cli.main(["teams", "--league", "champions"]) == 0
    assert "No hay partidos de la liga 2" in capsys.readouterr().out


def test_value_command(cli, capsys):
    assert cli.main(["demo"]) == 0
    assert cli.main(["train"]) == 0
    capsys.readouterr()
    assert cli.main(["predict", "--league", "colombia", "--limit", "1"]) == 0
    line = capsys.readouterr().out.splitlines()[1].split()
    home, away = line[1], line[3]  # "Equipo 4012 Equipo 4007" -> números de equipo
    assert cli.main(["value", "--home", home, "--away", away, "--odds", "1=2.1", "X=3.3", "2=3.6",
                     "O2.5=1.9", "U2.5=1.95", "--bankroll", "100000"]) == 0
    out = capsys.readouterr().out
    assert "Margen de la casa en 1/X/2" in out and "stake" in out


def test_value_unknown_fixture_lists_options(cli, capsys):
    assert cli.main(["demo"]) == 0
    assert cli.main(["train"]) == 0
    assert cli.main(["value", "--home", "zzz", "--away", "yyy", "--odds", "1=2"]) == 1


def test_xgb_train_explain_and_backtest(cli, capsys):
    assert cli.main(["demo"]) == 0
    assert cli.main(["train", "--model", "xgb"]) == 0
    assert cli.main(["explain", "--top", "3"]) == 0
    capsys.readouterr()
    assert cli.main(["predict", "--league", "colombia", "--limit", "1"]) == 0
    line = capsys.readouterr().out.splitlines()[1].split()
    assert cli.main(["explain", "--home", line[1], "--away", line[3]]) == 0
    assert cli.main(["backtest", "--models", "poisson", "--league", "colombia"]) == 0
    out = capsys.readouterr().out
    assert "Goles esperados del local" in out and "Por temporada" in out


def test_slate_with_and_without_odds(cli, capsys):
    import pandas as pd

    from futbol_ml import storage
    assert cli.main(["demo"]) == 0
    assert cli.main(["train"]) == 0
    assert cli.main(["slate", "--league", "colombia", "--top", "4", "--days", "30"]) == 0
    out = capsys.readouterr().out
    assert "PREDICCIONES" in out and "Top 4 por Elo" in out

    # Cuotas generosas para los pendientes: debe salir una cartera y su riesgo.
    feats = cli._match_features()
    upcoming = cli._upcoming(feats, "colombia")
    now = pd.Timestamp.now(tz="UTC")
    rows = [{"captured_at": now, "event_id": f"e{f}", "fixture_id": int(f), "league": "x", "event_start": d,
             "home_team": "h", "away_team": "a", "sportsbook": "dk", "market": "moneyline", "selection": s,
             "line": None, "odds": o, "is_main_line": True, "source_ts": "t"}
            for f, d in zip(upcoming["fixture_id"], upcoming["date"]) for s, o in (("1", 4.0), ("X", 4.0), ("2", 4.0))]
    storage.save_odds(pd.DataFrame(rows))
    assert cli.main(["slate", "--league", "colombia", "--top", "0", "--days", "30", "--bankroll", "1000"]) == 0
    out = capsys.readouterr().out
    assert "RIESGO DE LA JORNADA" in out and "stake_dinero" in out
