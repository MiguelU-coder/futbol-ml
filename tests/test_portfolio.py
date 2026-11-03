import numpy as np
import pandas as pd
import pytest

from futbol_ml.portfolio import PortfolioConfig, blend, build_slate, market_consensus, min_odds, simulate


def _cand(fixture, sel, p_model, p_market, odds):
    return {"fixture_id": fixture, "partido": f"P{fixture}", "selection": sel,
            "p_modelo": p_model, "p_mercado": p_market, "mejor_cuota": odds}


def test_market_consensus_averages_books_and_takes_best_price():
    latest = pd.DataFrame([
        {"fixture_id": 1, "sportsbook": "dk", "selection": s, "odds": o} for s, o in (("1", 2.0), ("X", 3.4), ("2", 3.8))
    ] + [
        {"fixture_id": 1, "sportsbook": "fd", "selection": s, "odds": o} for s, o in (("1", 2.1), ("X", 3.3), ("2", 3.6))
    ] + [{"fixture_id": 1, "sportsbook": "dk", "selection": "O2.5", "odds": 1.9}])
    m = market_consensus(latest).set_index("selection")
    assert m.loc["1", "mejor_cuota"] == 2.1
    assert m.loc[["1", "X", "2"], "p_mercado"].sum() == pytest.approx(1)
    assert np.isnan(m.loc["O2.5", "p_mercado"])  # sin U2.5 no hay probabilidad sin margen


def test_blend_falls_back_to_model_without_market():
    out = blend(pd.Series([0.6, 0.6]), pd.Series([0.4, np.nan]), 0.25)
    assert out.tolist() == pytest.approx([0.45, 0.6])


def test_min_odds():
    assert min_odds(0.5, 0.05) == pytest.approx(2.1)


def test_slate_one_bet_per_match_caps_and_filters():
    cfg = PortfolioConfig(model_weight=1.0, kelly_fraction=0.5, max_stake=0.03, max_exposure=0.05, min_ev=0.03, max_odds=6)
    candidates = pd.DataFrame([
        _cand(1, "1", 0.60, 0.50, 2.2),     # EV +32 %
        _cand(1, "O2.5", 0.60, 0.50, 2.0),  # mismo partido, menor EV: se descarta
        _cand(2, "2", 0.55, 0.45, 2.3),
        _cand(3, "X", 0.30, 0.28, 3.3),     # EV -1 %: no entra
        _cand(4, "1", 0.30, 0.10, 9.0),     # cuota > max_odds
        _cand(5, "1X", 0.90, np.nan, 1.5),  # doble oportunidad: no se puede quitar margen
    ])
    slate = build_slate(candidates, cfg)
    assert sorted(slate["fixture_id"]) == [1, 2]
    assert slate.loc[slate.fixture_id == 1, "selection"].item() == "1"
    assert (slate["stake"] <= 0.03 + 1e-12).all()
    assert slate["stake"].sum() == pytest.approx(0.05)  # se reparte el tope de la jornada


def test_slate_empty_when_market_dominates():
    cfg = PortfolioConfig(model_weight=0.0)
    slate = build_slate(pd.DataFrame([_cand(1, "1", 0.7, 0.45, 2.1)]), cfg)  # EV con mercado: -5.5 %
    assert slate.empty


def test_simulate_matches_analytic_expectation():
    slate = pd.DataFrame({"stake": [0.02, 0.01], "mejor_cuota": [2.0, 3.0], "p_final": [0.6, 0.4], "p_mercado": [0.5, 0.3]})
    sim = simulate(slate, "p_final", n=200_000)
    expected = 0.02 * (0.6 * 2 - 1) + 0.01 * (0.4 * 3 - 1)
    assert sim["ganancia_esperada"] == pytest.approx(expected, abs=5e-4)
    assert sim["peor"] == pytest.approx(-0.03)
    assert simulate(slate, "p_mercado")["ganancia_esperada"] < sim["ganancia_esperada"]
    assert simulate(slate.iloc[0:0], "p_final")["p_perder"] == 0
