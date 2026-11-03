import numpy as np
import pytest

from futbol_ml.betting import (StakeConfig, evaluate_bets, expected_value, fair_probabilities,
                               kelly_fraction, parse_odds)
from futbol_ml.markets import market_probabilities, score_matrix, top_scores
from futbol_ml.models.match_model import outcome_probabilities


def test_score_matrix_sums_to_one():
    assert score_matrix(1.4, 1.1).sum() == pytest.approx(1)


def test_markets_are_consistent():
    p = market_probabilities(1.6, 0.9)
    assert p["1"] + p["X"] + p["2"] == pytest.approx(1)
    assert p["1X"] == pytest.approx(p["1"] + p["X"])
    assert p["O2.5"] + p["U2.5"] == pytest.approx(1)
    assert p["O0.5"] > p["O1.5"] > p["O2.5"] > p["O3.5"]
    assert p["1"] > p["2"]


def test_markets_match_the_model_1x2():
    p = market_probabilities(1.6, 0.9)
    model = outcome_probabilities(np.array([1.6]), np.array([0.9]), 10)[0]
    assert [p["1"], p["X"], p["2"]] == pytest.approx(model.tolist(), abs=1e-9)


def test_btts_and_zero_zero():
    p = market_probabilities(1.0, 1.0)
    poisson_zero = np.exp(-1)
    assert p["BTTS"] == pytest.approx((1 - poisson_zero) ** 2, abs=1e-6)
    assert dict(top_scores(1.0, 1.0, 5))["0-0"] == pytest.approx(poisson_zero**2, abs=1e-6)


def test_ev_and_kelly_worked_example():
    assert expected_value(0.5, 2.2) == pytest.approx(0.10)
    assert kelly_fraction(0.5, 2.2) == pytest.approx(0.0833, abs=1e-4)
    assert kelly_fraction(0.4, 2.2) == 0


def test_fair_probabilities_remove_margin():
    fair, margins = fair_probabilities({"1": 2.0, "X": 3.4, "2": 3.8, "O2.5": 1.9})
    assert sum(fair[k] for k in ("1", "X", "2")) == pytest.approx(1)
    assert margins["1/X/2"] == pytest.approx(1 / 2 + 1 / 3.4 + 1 / 3.8 - 1)
    assert "O2.5" not in fair  # falta la cuota de U2.5: no se puede quitar el margen


def test_parse_odds_accepts_lowercase_and_commas():
    assert parse_odds(["x=3,10", "o2.5=1.9"]) == {"X": 3.1, "O2.5": 1.9}
    with pytest.raises(ValueError, match="mayor que 1"):
        parse_odds(["1=0.9"])
    with pytest.raises(ValueError, match="SELECCIÓN=CUOTA"):
        parse_odds(["1:2.0"])


def test_evaluate_bets_stakes_only_positive_ev_and_caps():
    probs = {"1": 0.70, "X": 0.20, "2": 0.10}
    table = evaluate_bets(probs, {"1": 2.0, "X": 3.0, "2": 8.0}, StakeConfig(0.5, 0.05), bankroll=1000).set_index("seleccion")
    assert table.loc["1", "ev"] == pytest.approx(0.4)
    assert table.loc["1", "stake_%"] == pytest.approx(5)          # Kelly/2 = 20 %, tope 5 %
    assert table.loc["1", "stake"] == 50
    assert table.loc["X", "stake_%"] == 0 and table.loc["2", "stake_%"] == 0


def test_evaluate_bets_rejects_unknown_selection():
    with pytest.raises(ValueError, match="O9.5"):
        evaluate_bets({"1": 0.5}, {"O9.5": 2.0})
