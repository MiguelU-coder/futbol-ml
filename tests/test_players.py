import numpy as np
import pandas as pd
import pytest

from futbol_ml.features.players import aggregate_player_seasons, build_player_features, build_training_pairs
from futbol_ml.models.player_model import project_players, train_and_evaluate


def test_aggregates_player_with_two_teams_in_one_season():
    base = {"player_id": 1, "name": "X", "age": 25.0, "position": "Attacker", "league_id": 239, "season": 2024,
            "appearances": 10.0, "goals": 2.0, "assists": 1.0, "shots_total": 10.0, "shots_on": 5.0,
            "passes_key": 3.0, "passes_total": 100.0, "tackles": 1.0, "dribbles_success": 2.0}
    rows = pd.DataFrame([
        {**base, "team_id": 1, "team_name": "A", "minutes": 900.0, "rating": 7.0},
        {**base, "team_id": 2, "team_name": "B", "minutes": 300.0, "rating": 6.0},
    ])
    agg = aggregate_player_seasons(rows)
    assert len(agg) == 1
    assert agg.iloc[0]["minutes"] == 1200 and agg.iloc[0]["goals"] == 4
    assert np.isclose(agg.iloc[0]["rating"], 6.75)


def test_per90_and_training_pairs(players):
    features = build_player_features(players)
    row = features.iloc[0]
    assert np.isclose(row["goals_p90"], row["goals"] * 90 / row["minutes"])
    pairs = build_training_pairs(features, min_minutes=450)
    assert (pairs["next_season"] == pairs["season"] + 1).all()
    assert pairs["next_ga_p90"].notna().all()


def test_player_model_trains_and_projects(players):
    features = build_player_features(players)
    model, metrics = train_and_evaluate(features)
    assert metrics["mae"] < metrics["mae_baseline_same_as_last"]
    ranking = project_players(model, features, min_minutes=450)
    assert (ranking["season"] == 2024).all()
    assert ranking["projected_ga_p90"].is_monotonic_decreasing


def test_needs_consecutive_seasons(players):
    single = build_player_features(players[players["season"] == 2024])
    with pytest.raises(ValueError, match="dos temporadas"):
        train_and_evaluate(single)
