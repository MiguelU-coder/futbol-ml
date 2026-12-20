from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from futbol_ml import match_report as mr
from futbol_ml.features.matches import build_match_features, is_finished
from futbol_ml.features.venues import add_venue_features
from futbol_ml.models.match_model import MatchModel
from futbol_ml.portfolio import PortfolioConfig
from futbol_ml.synthetic import synthetic_matches

CFG = PortfolioConfig(model_weight=0.3, min_ev=0.03)
TEAMS = SimpleNamespace(home="Millonarios", away="América de Cali")


def _cand(sel, p_model, p_market, odds):
    p_final = 0.3 * p_model + 0.7 * p_market
    return {"fixture_id": 1, "partido": "M vs A", "selection": sel, "p_modelo": p_model,
            "p_mercado": p_market, "p_final": p_final, "mejor_cuota": odds}


def test_bet_table_marks_only_blended_value_as_bet():
    candidates = pd.DataFrame([
        _cand("2", 0.30, 0.235, 3.85),   # solo el modelo ve valor: a vigilar
        _cand("1", 0.70, 0.60, 1.90),    # final 0.63 -> EV +19.7 %: se apuesta
        _cand("X", 0.25, 0.27, 3.30),
    ])
    bets = mr.bet_table(candidates, CFG).set_index("selection")
    assert bets.loc["1", "apostar"] and bets.loc["1", "stake"] > 0
    assert not bets.loc["2", "apostar"] and bets.loc["2", "ev_modelo"] == pytest.approx(0.155)
    assert bets.loc["X", "stake"] == 0


def test_explain_bet_distinguishes_bet_watch_and_reject():
    bets = mr.bet_table(pd.DataFrame([
        _cand("1", 0.70, 0.60, 1.90), _cand("2", 0.30, 0.235, 3.85), _cand("X", 0.25, 0.27, 3.30),
    ]), CFG).set_index("selection", drop=False)
    assert mr.explain_bet(bets.loc["1"], TEAMS, CFG).startswith("✅ **Gana Millonarios")
    watch = mr.explain_bet(bets.loc["2"], TEAMS, CFG)
    assert watch.startswith("⚠️") and "solo el modelo" in watch and "Haría falta una cuota de" in watch
    assert mr.explain_bet(bets.loc["X"], TEAMS, CFG).startswith("❌ **Empate")


def test_card_lines_are_consistent():
    lines = mr.card_lines(6.1)
    odds = lines["Cuota justa"].tolist()
    assert odds == sorted(odds)  # más tarjetas -> menos probable -> cuota más alta
    assert odds[1] == pytest.approx(1.38, abs=0.01)  # más de 4.5 con media 6.1


def test_odds_movement_removes_margin_per_snapshot():
    t0, t1 = pd.Timestamp("2026-11-02", tz="UTC"), pd.Timestamp("2026-11-03", tz="UTC")
    rows = [(t, "dk", s, o) for t, prices in ((t0, (2.0, 3.4, 3.8)), (t1, (1.8, 3.5, 4.4)))
            for s, o in zip(("1", "X", "2"), prices)]
    moves = mr.odds_movement(pd.DataFrame(rows, columns=["captured_at", "sportsbook", "selection", "odds"]))
    assert moves[["1", "X", "2"]].sum(axis=1).tolist() == pytest.approx([1, 1])
    assert moves["1"].iloc[1] > moves["1"].iloc[0]  # la cuota del local bajó: su probabilidad sube


def test_match_data_end_to_end_with_all_plots():
    matches = synthetic_matches(league_id=4497, seasons=[2024, 2025])
    features = add_venue_features(build_match_features(matches), None)
    model = MatchModel.fit(features[is_finished(features)])
    upcoming = features[~is_finished(features)].sort_values("date").iloc[0]
    kickoff = pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)
    features.loc[features["fixture_id"] == upcoming["fixture_id"], "date"] = kickoff
    odds = pd.DataFrame([
        {"fixture_id": upcoming["fixture_id"], "sportsbook": "dk", "selection": s, "odds": o,
         "captured_at": kickoff - pd.Timedelta(hours=h), "event_start": kickoff}
        for h in (2, 10) for s, o in (("1", 2.1), ("X", 3.3), ("2", 3.6), ("X2", 1.7), ("O2.5", 1.9), ("U2.5", 1.9))
    ])
    stats = pd.DataFrame({
        "league_id": 4497, "season": int(upcoming["season"]), "team_id": [upcoming["home_id"], upcoming["away_id"]],
        "equipo": [upcoming["home_name"], upcoming["away_name"]], "pj": 30, "amarillas": [90, 75], "rojas": [4, 6], "faltas": 360,
    })

    data = mr.match_data(model, features, matches, odds, stats, 4497, upcoming["home_name"], upcoming["away_name"], CFG)

    assert set(data.bets["selection"]) == {"1", "X", "2", "X2", "O2.5", "U2.5"}
    x2 = data.bets.set_index("selection").loc["X2"]
    assert x2["p_final"] == pytest.approx(data.bets.set_index("selection").loc[["X", "2"], "p_final"].sum())
    assert len(mr.bets_summary(data, 500_000)) == 6
    assert mr.card_rates(data)["equipo"].tolist()[0] == upcoming["home_name"]
    for fig in (mr.plot_ev(data, CFG), mr.plot_1x2(data), mr.plot_scores(data), mr.plot_total_goals(data),
                mr.plot_odds_movement(data), mr.plot_contributions(data), mr.plot_elo(data), mr.plot_cards(data)):
        assert fig is not None
    plt.close("all")


def test_match_data_unknown_match_fails_clearly():
    matches = synthetic_matches(league_id=4497, seasons=[2025])
    features = add_venue_features(build_match_features(matches), None)
    model = MatchModel.fit(features[is_finished(features)])
    with pytest.raises(ValueError, match="Equipo Fantasma"):
        mr.match_data(model, features, matches, pd.DataFrame(), pd.DataFrame(), 4497, "Equipo Fantasma", "Otro", CFG)
