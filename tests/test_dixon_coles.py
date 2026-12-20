import numpy as np
import pytest

from futbol_ml.markets import dixon_coles_tau, market_probabilities, score_matrix, top_scores
from futbol_ml.models.match_model import MatchModel, fit_rho, outcome_probabilities


def test_tau_keeps_total_probability_without_renormalizing():
    lh, la, rho = 1.4, 1.1, -0.12
    goals = np.arange(2)
    p00, p01, p10, p11 = (np.exp(-lh - la) * lh**i * la**j for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    tau = dixon_coles_tau(goals[:, None], goals[None, :], lh, la, rho)
    assert (tau * [[p00, p01], [p10, p11]]).sum() == pytest.approx(p00 + p01 + p10 + p11)


def test_rho_zero_is_independent_poisson():
    np.testing.assert_allclose(score_matrix(1.3, 0.9, rho=0.0), score_matrix(1.3, 0.9))


def test_negative_rho_raises_low_draws():
    base, dc = score_matrix(1.2, 1.0), score_matrix(1.2, 1.0, rho=-0.1)
    assert dc[0, 0] > base[0, 0] and dc[1, 1] > base[1, 1]
    assert dc[1, 0] < base[1, 0] and dc[0, 1] < base[0, 1]
    assert dc.sum() == pytest.approx(1)
    assert market_probabilities(1.2, 1.0, -0.1)["X"] > market_probabilities(1.2, 1.0)["X"]
    assert dict(top_scores(1.2, 1.0, 10, rho=-0.1))["0-0"] == pytest.approx(dc[0, 0])


def test_markets_match_model_1x2_with_rho():
    p = market_probabilities(1.6, 0.9, -0.08)
    model = outcome_probabilities(np.array([1.6]), np.array([0.9]), 10, rho=-0.08)[0]
    assert [p["1"], p["X"], p["2"]] == pytest.approx(model.tolist(), abs=1e-9)


def test_fit_rho_recovers_simulated_value():
    rng = np.random.default_rng(0)
    n, true_rho = 20000, -0.15
    lh, la = rng.uniform(0.8, 2.0, n), rng.uniform(0.6, 1.5, n)
    home, away = np.empty(n, int), np.empty(n, int)
    for k in range(n):
        m = score_matrix(lh[k], la[k], true_rho)
        idx = rng.choice(m.size, p=m.ravel())
        home[k], away[k] = divmod(idx, m.shape[1])
    assert fit_rho(home, away, lh, la) == pytest.approx(true_rho, abs=0.04)


def test_model_estimates_rho_and_returns_it(matches):
    from futbol_ml.features.matches import build_match_features, is_finished

    features = build_match_features(matches)
    played = features[is_finished(features)]
    model = MatchModel.fit(played)
    assert -0.3 <= model.rho <= 0.3
    pred = model.predict(played.tail(3))
    assert (pred["rho"] == model.rho).all()
    independent = model.predict(played.tail(3), rho=0.0)
    np.testing.assert_allclose(pred[["xg_home", "xg_away"]], independent[["xg_home", "xg_away"]])
