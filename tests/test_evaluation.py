import numpy as np
import pandas as pd
import pytest

from futbol_ml import evaluation
from futbol_ml.backtest import walk_forward
from futbol_ml.config import MatchModelConfig
from futbol_ml.features.matches import build_match_features, is_finished
from futbol_ml.models.match_model import MatchModel, recency_weights


def _preds(model, probs, results, months):
    probs = np.asarray(probs, float)
    return pd.DataFrame({"fixture_id": range(len(results)), "model": model, "result": results, "month": months,
                         "p_home": probs[:, 0], "p_draw": probs[:, 1], "p_away": probs[:, 2]})


def test_rps_and_log_loss_known_values():
    scored = evaluation.per_match_scores(_preds("m", [[1, 0, 0], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]],
                                                ["H", "A", "A"], ["2024-01"] * 3))
    # Acierto total: RPS 0. Local 50 % y gana el visitante: ((0.5)^2 + (0.8)^2) / 2.
    assert scored["rps"].tolist() == pytest.approx([0, (0.25 + 0.64) / 2, (0.04 + 0.25) / 2])
    assert scored["log_loss"].iloc[1] == pytest.approx(-np.log(0.2))


def test_rps_penalises_distant_misses_more():
    near = evaluation.per_match_scores(_preds("m", [[0.1, 0.8, 0.1]], ["H"], ["2024-01"]))["rps"].iloc[0]
    far = evaluation.per_match_scores(_preds("m", [[0.1, 0.1, 0.8]], ["H"], ["2024-01"]))["rps"].iloc[0]
    assert far > near


def test_compare_detects_real_improvement_and_noise():
    rng = np.random.default_rng(1)
    n = 600
    results = rng.choice(["H", "D", "A"], size=n, p=[0.5, 0.25, 0.25])
    months = np.repeat([f"2024-{m:02d}" for m in range(1, 13)], n // 12)
    good = np.where(results[:, None] == np.array(["H", "D", "A"]), 0.6, 0.2)
    flat = np.tile([0.45, 0.27, 0.28], (n, 1))
    scored = evaluation.per_match_scores(pd.concat([_preds("flat", flat, results, months),
                                                   _preds("good", good, results, months),
                                                   _preds("same", flat, results, months)]))
    real = evaluation.compare(scored, "flat", "good")
    assert real.verdict == "mejor" and real.ci_high < 0 and real.p_better > 0.99
    assert evaluation.compare(scored, "good", "flat").verdict == "peor"
    assert evaluation.compare(scored, "flat", "same").verdict == "sin diferencia clara"
    assert "Mejora real" in real.sentence()


def test_wilson_interval_contains_proportion_and_handles_extremes():
    low, high = evaluation.wilson_interval(np.array([0, 5, 20]), np.array([20, 20, 20]))
    assert low[0] == pytest.approx(0, abs=1e-12) and high[0] > 0
    assert low[1] < 0.25 < high[1]
    assert high[2] == pytest.approx(1)


def test_calibration_flags_a_biased_model():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.2, 0.8, 5000)
    honest = pd.Series(rng.random(5000) < p)
    inflated = pd.Series(p + 0.15)
    assert not evaluation.calibration_table(pd.Series(p), honest)["fuera"].any()
    assert evaluation.calibration_table(inflated, honest)["fuera"].any()
    assert evaluation.calibration_gap(inflated, honest)[2] < -2


def test_recency_weights_halve_each_half_life():
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-07-01", "2024-12-31"], utc=True))
    w = recency_weights(dates, 365)
    assert w[-1] == 1 and w[0] == pytest.approx(0.5, rel=0.01)
    assert recency_weights(dates, None) is None


def test_weighted_model_fits_and_backtest_names_variants(matches):
    features = build_match_features(matches)
    played = features[is_finished(features)]
    model = MatchModel.fit(played, MatchModelConfig(half_life_days=180))
    assert np.isfinite(model.predict(played.tail(5))[["xg_home", "xg_away"]].to_numpy()).all()

    preds = walk_forward(features, ("poisson",), min_train=200, half_lives=(None, 365))
    assert set(preds["model"]) == {"base", "poisson", "poisson+dc", "poisson+t365d", "poisson+dc+t365d"}
    scored = evaluation.per_match_scores(preds)
    assert evaluation.addon_pairs(scored["model"].unique()) == [
        ("poisson", "poisson+dc"), ("poisson+dc", "poisson+dc+t365d"), ("poisson", "poisson+t365d")]
    notes = evaluation.recommendations(scored, n_boot=200)
    assert notes[0].startswith("**Modelo recomendado") and any("Dixon-Coles" in n for n in notes)
    table = evaluation.metric_table(scored, n_boot=200)
    assert (table["ic_bajo"] <= table["valor"]).all() and (table["valor"] <= table["ic_alto"]).all()
    assert table.loc[table["model"] == "base", "metrica"].tolist() == ["log_loss", "rps"]
