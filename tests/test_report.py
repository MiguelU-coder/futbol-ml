import pandas as pd

from futbol_ml import portfolio, report
from futbol_ml.features.matches import build_match_features, is_finished
from futbol_ml.models.match_model import MatchModel


def _data(matches, odds_value=None, weight=0.3):
    feats = build_match_features(matches)
    model = MatchModel.fit(feats[is_finished(feats)])
    from futbol_ml import jornada
    games = jornada.select_matches(feats, matches, 239, days=30, top=0)
    odds = pd.DataFrame(columns=["fixture_id", "sportsbook", "selection", "odds"])
    if odds_value:
        odds = pd.DataFrame([{"fixture_id": int(f), "sportsbook": "dk", "selection": s, "odds": odds_value}
                             for f in games["fixture_id"] for s in ("1", "X", "2")])
    cfg = portfolio.PortfolioConfig(model_weight=weight)
    inputs = report.ReportInputs(239, days=30, top=0, bankroll=1000)
    return report.jornada_data(model, feats, matches, odds, inputs, cfg), cfg


def test_guide_without_odds_has_min_odds_but_no_value(matches):
    data, cfg = _data(matches)
    guide = report.guide_table(data, cfg, 1000)
    assert set(guide["Selección"]) >= {"Empate", "Más de 2.5 goles", "Ambos marcan"}
    assert (guide["Hay valor"] == "").all()
    assert data.slate.empty and data.last_odds is None
    row = data.guide.iloc[0]
    assert row.cuota_minima > row.cuota_justa  # exigir EV mínimo encarece la cuota


def test_generous_odds_produce_recommendations_and_charts(matches):
    data, cfg = _data(matches, odds_value=4.0, weight=0.5)
    assert not data.slate.empty
    table = report.recommendations_table(data, cfg, 1000)
    assert list(table.columns)[:3] == ["Partido", "Apuesta", "Cuota mínima"]
    assert table["Stake"].str.contains(r"\$").all()
    assert report.guide_table(data, cfg, None)["Hay valor"].eq("sí").any()
    for plot in (report.plot_probabilities, report.plot_min_vs_best, report.plot_risk):
        assert plot(data) is not None


def test_selection_label():
    assert report.selection_label("1", "Nacional", "Pereira") == "Gana Nacional"
    assert report.selection_label("U2.5", "a", "b") == "Menos de 2.5 goles"
