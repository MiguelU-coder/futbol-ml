import numpy as np
import pandas as pd

from futbol_ml.config import MatchModelConfig
from futbol_ml.features.matches import build_match_features, elo_update, outcome_label


def _match(fid, day, home, away, hg, ag, status="FT"):
    return {"fixture_id": fid, "date": pd.Timestamp(f"2024-01-{day:02d}", tz="UTC"), "status": status,
            "home_id": home, "away_id": away, "home_goals": hg, "away_goals": ag}


def test_elo_update_is_zero_sum_and_rewards_winner():
    new_home, new_away = elo_update(1500, 1500, 3, 0, MatchModelConfig())
    assert new_home > 1500 > new_away
    assert np.isclose(new_home + new_away, 3000)


def test_features_use_only_prior_matches():
    frame = pd.DataFrame([_match(1, 1, 1, 2, 4, 0), _match(2, 2, 1, 2, 0, 0)])
    feats = build_match_features(frame)
    first, second = feats.iloc[0], feats.iloc[1]
    assert first["elo_diff"] == MatchModelConfig().elo_home_advantage and np.isnan(first["home_gf_avg"])
    assert second["elo_diff"] > 0
    assert second["home_gf_avg"] == 4 and second["away_ga_avg"] == 4


def test_unplayed_matches_do_not_update_state():
    frame = pd.DataFrame([_match(1, 1, 1, 2, None, None, "NS"), _match(2, 2, 1, 2, None, None, "NS")])
    feats = build_match_features(frame)
    assert (feats["elo_diff"] == MatchModelConfig().elo_home_advantage).all()
    assert (feats["home_matches_played"] == 0).all()


def test_input_frame_is_not_mutated(matches):
    before = matches.copy()
    build_match_features(matches)
    pd.testing.assert_frame_equal(matches, before)


def test_outcome_label():
    frame = pd.DataFrame({"home_goals": [2, 1, 0], "away_goals": [0, 1, 3]})
    assert outcome_label(frame).tolist() == ["H", "D", "A"]


def _season_match(fid, season, home, away, hg, ag):
    return {**_match(fid, 1, home, away, hg, ag), "date": pd.Timestamp(f"{season}-03-{fid:02d}", tz="UTC"),
            "season": season}


def test_promoted_team_starts_below_average():
    cfg = MatchModelConfig(elo_promoted_offset=-100, elo_season_regression=0)
    frame = pd.DataFrame([
        _season_match(1, 2024, 1, 2, 1, 1),
        _season_match(2, 2025, 1, 3, 1, 1),  # el equipo 3 asciende en 2025
    ])
    feats = build_match_features(frame, cfg).set_index("fixture_id")
    assert feats.loc[1, "away_elo"] == 1500  # primera temporada cargada: no se sabe quién ascendió
    assert feats.loc[2, "away_elo"] == 1400


def test_returning_team_is_capped_but_weaker_team_keeps_rating():
    from collections import defaultdict

    from futbol_ml.features.matches import start_of_season

    cfg = MatchModelConfig(elo_promoted_offset=-100, elo_season_regression=0)
    elo = defaultdict(lambda: 1500.0, {1: 1600.0, 2: 1300.0})
    seasons = defaultdict(set, {1: {2023}, 2: {2023}})
    for team in (1, 2):
        start_of_season(elo, seasons, team, 2025, first_season=2023, cfg=cfg)  # se saltaron 2024
    assert elo[1] == 1400 and elo[2] == 1300
    start_of_season(elo, seasons, 1, 2026, first_season=2023, cfg=cfg)  # jugó 2025: no ascendió
    assert elo[1] == 1400


def test_season_regression_pulls_rating_toward_mean():
    from collections import defaultdict

    from futbol_ml.features.matches import start_of_season

    cfg = MatchModelConfig(elo_season_regression=0.2)
    elo = defaultdict(lambda: 1500.0, {1: 1600.0, 2: 1400.0})
    seasons = defaultdict(set, {1: {2025}, 2: {2025}})
    for team in (1, 2):
        start_of_season(elo, seasons, team, 2026, first_season=2025, cfg=cfg)
    assert elo[1] == 1580 and elo[2] == 1420


def test_venue_specific_form():
    frame = pd.DataFrame([
        _match(1, 1, 1, 2, 3, 0),   # 1 gana de local
        _match(2, 2, 3, 1, 2, 0),   # 1 pierde de visitante
        _match(3, 3, 1, 3, 0, 0),
    ])
    feats = build_match_features(frame).set_index("fixture_id")
    assert feats.loc[3, "home_points_home"] == 3      # solo cuenta su partido de local
    assert feats.loc[3, "home_points_avg"] == 1.5     # forma general: 3 y 0
    assert feats.loc[3, "away_points_away"] == np.nan or np.isnan(feats.loc[3, "away_points_away"])
