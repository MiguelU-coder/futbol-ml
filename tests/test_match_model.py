import numpy as np
import pytest

from futbol_ml.features.matches import build_match_features, is_finished
from futbol_ml.models.match_model import outcome_probabilities, train_and_evaluate


def test_outcome_probabilities_sum_to_one_and_favour_stronger_side():
    probs = outcome_probabilities(np.array([2.5, 0.5]), np.array([0.5, 2.5]), max_goals=10)
    assert np.allclose(probs.sum(axis=1), 1)
    assert probs[0, 0] > probs[0, 2]
    assert probs[1, 2] > probs[1, 0]


def test_model_beats_base_rate_baseline(matches):
    model, metrics = train_and_evaluate(build_match_features(matches))
    assert metrics["log_loss"] < metrics["log_loss_baseline"]
    assert metrics["brier"] < metrics["brier_baseline"]


def test_predicts_upcoming_fixtures(matches):
    features = build_match_features(matches)
    model, _ = train_and_evaluate(features)
    upcoming = features[~is_finished(features)]
    preds = model.predict(upcoming)
    assert len(preds) == len(upcoming) > 0
    assert np.allclose(preds[["p_home", "p_draw", "p_away"]].sum(axis=1), 1)
    assert (preds[["xg_home", "xg_away"]] > 0).all().all()


def test_requires_minimum_matches(matches):
    with pytest.raises(ValueError, match="al menos 50"):
        train_and_evaluate(build_match_features(matches.head(20)))
