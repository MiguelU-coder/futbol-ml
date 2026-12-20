from dataclasses import replace

import numpy as np
import pytest

from futbol_ml.backtest import summarize, walk_forward
from futbol_ml.config import MatchModelConfig
from futbol_ml.features.matches import build_match_features, is_finished
from futbol_ml.models.match_model import MatchModel, train_and_evaluate


@pytest.fixture(scope="module")
def features(matches):
    return build_match_features(matches)


@pytest.mark.parametrize("kind", ["poisson", "xgb"])
def test_both_models_beat_baseline(features, kind):
    model, metrics = train_and_evaluate(features, kind=kind)
    assert model.kind == kind
    assert metrics["log_loss"] < metrics["log_loss_baseline"]


@pytest.mark.parametrize("kind", ["poisson", "xgb"])
def test_contributions_add_up_to_prediction(features, kind):
    played = features[is_finished(features)]
    model = MatchModel.fit(played, kind=kind)
    sample = played.tail(5)
    for side, col in (("home", "xg_home"), ("away", "xg_away")):
        contrib = model.contributions(sample, side)
        assert list(contrib.columns) == model.columns + ["base"]
        np.testing.assert_allclose(np.exp(contrib.sum(axis=1)), model.predict(sample)[col], rtol=1e-4)


def test_unknown_model_kind(features):
    with pytest.raises(ValueError, match="desconocido"):
        MatchModel.fit(features[is_finished(features)], kind="random_forest")


def test_walk_forward_only_uses_past(features):
    preds = walk_forward(features, ("poisson",), min_train=200)
    assert set(preds["model"]) == {"base", "poisson", "poisson+dc"}
    played = features[is_finished(features)].set_index("fixture_id")
    first_month = preds["month"].min()
    first_test_date = played.loc[preds[preds["month"] == first_month]["fixture_id"], "date"].min()
    n_before = (played["date"] < first_test_date.normalize().replace(day=1)).sum()
    assert n_before >= 200
    probs = preds[["p_home", "p_draw", "p_away"]].sum(axis=1)
    np.testing.assert_allclose(probs, 1, atol=1e-6)
    table = summarize(preds)
    assert table.loc["poisson", "log_loss"] < table.loc["base", "log_loss"]
    assert "season" in summarize(preds, by="season").index.names


def test_walk_forward_needs_enough_data(features):
    with pytest.raises(ValueError, match="suficientes"):
        walk_forward(features.head(100), ("poisson",))


def test_dixon_coles_off_by_default_but_estimable(features):
    played = features[is_finished(features)]
    assert MatchModel.fit(played).rho == 0.0
    assert MatchModel.fit(played, replace(MatchModelConfig(), dixon_coles=True)).rho != 0.0


def test_excluded_feature_groups_leave_the_model(features):
    played = features[is_finished(features)]
    model = MatchModel.fit(played, MatchModelConfig(exclude_features=("elo", "altitud")))
    assert not any("elo" in c or "altitude" in c for c in model.columns)
    assert list(model.contributions(played.tail(3), "home").columns) == model.columns + ["base"]
    with pytest.raises(ValueError, match="desconocidos"):
        MatchModel.fit(played, MatchModelConfig(exclude_features=("nada",)))


def test_walk_forward_toggles_groups_and_conclusions(features):
    from futbol_ml import evaluation

    preds = walk_forward(features, ("poisson",), min_train=200, groups=("forma", "descanso"))
    # forma se usa por defecto (se quita); descanso está apagado (se añade)
    assert set(preds["model"]) == {"base", "poisson", "poisson+dc", "poisson-forma", "poisson+descanso"}
    pairs = evaluation.addon_pairs(set(preds["model"]))
    assert ("poisson-forma", "poisson") in pairs and ("poisson", "poisson+descanso") in pairs
    assert ("poisson", "poisson+dc") in pairs
    notes = evaluation.recommendations(evaluation.per_match_scores(preds), n_boot=200)
    assert any("Las variables de forma" in note for note in notes)
    assert any("Las variables de descanso" in note for note in notes)
