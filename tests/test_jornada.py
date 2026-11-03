import pandas as pd

from futbol_ml import jornada
from futbol_ml.features.matches import build_match_features
from futbol_ml.models.match_model import MatchModel
from futbol_ml.portfolio import PortfolioConfig


def test_top_elo_and_select_matches(matches):
    feats = build_match_features(matches)
    top = jornada.top_elo(matches, 239, 3)
    assert len(top) == 3 and top["elo"].is_monotonic_decreasing
    assert top["equipo"].str.startswith("Equipo").all()

    all_games = jornada.select_matches(feats, matches, 239, days=30, top=0)
    top_games = jornada.select_matches(feats, matches, 239, days=30, top=3)
    best = set(top["team_id"])
    assert len(all_games) >= len(top_games) > 0
    assert (top_games["home_id"].isin(best) | top_games["away_id"].isin(best)).all()

    first = all_games.iloc[0]
    one = jornada.select_matches(feats, matches, 239, days=30, home=first.home_name, away=first.away_name)
    assert one["fixture_id"].tolist() == [first.fixture_id]
    assert jornada.select_matches(feats, matches, 239, days=0, top=0).empty


def test_build_candidates_blends_only_where_market_exists(matches):
    feats = build_match_features(matches)
    games = jornada.select_matches(feats, matches, 239, days=30, top=0).head(2)
    model = MatchModel.fit(feats[feats["home_goals"].notna()])
    f1 = int(games.iloc[0]["fixture_id"])
    odds = pd.DataFrame([{"fixture_id": f1, "sportsbook": "dk", "selection": s, "odds": 3.0} for s in ("1", "X", "2")])
    preds, cand = jornada.build_candidates(model, games, odds, PortfolioConfig(model_weight=0.5))
    assert len(preds) == 2
    one = cand[(cand.fixture_id == f1) & (cand.selection == "1")].iloc[0]
    assert one.p_mercado == 1 / 3 and one.p_final == (one.p_modelo + 1 / 3) / 2
    other = cand[cand.fixture_id != f1]
    assert other["p_mercado"].isna().all() and (other["p_final"] == other["p_modelo"]).all()
