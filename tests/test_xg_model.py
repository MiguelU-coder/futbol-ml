import numpy as np
import pandas as pd

from futbol_ml.models import xg_model


def _shots(season, n, close_rate, far_rate, seed=0):
    """Tiros sintéticos: los de cerca entran con `close_rate`, los de fuera del área con `far_rate`."""
    rng = np.random.default_rng(seed)
    zone = np.where(np.arange(n) % 2 == 0, "area_chica", "fuera_area")
    goal = rng.random(n) < np.where(zone == "area_chica", close_rate, far_rate)
    return pd.DataFrame({"espn_id": np.arange(n) // 20 + season * 1000, "season": season,
                         "side": np.where(np.arange(n) % 4 < 2, "home", "away"), "zone": zone,
                         "body": "pie", "assist": "ninguna", "penalty": 0, "free_kick": 0, "goal": goal.astype(int)})


def test_xg_learns_zone_rates():
    shots = _shots(2024, 4000, 0.4, 0.04)
    xg = xg_model.fit_xg(shots).predict_proba(xg_model.design_matrix(shots))[:, 1]
    assert 0.33 < xg[shots["zone"] == "area_chica"].mean() < 0.47
    assert xg[shots["zone"] == "fuera_area"].mean() < 0.07


def test_shot_xg_uses_only_previous_seasons():
    # 2025 tiene tasas muy distintas: si se usara a sí misma, su xG de cerca rondaría 0.9.
    shots = pd.concat([_shots(2024, 4000, 0.4, 0.04), _shots(2025, 4000, 0.9, 0.5, seed=1)], ignore_index=True)
    xg = xg_model.shot_xg(shots)
    close_2025 = xg[(shots["season"] == 2025) & (shots["zone"] == "area_chica")]
    assert close_2025.mean() < 0.5
    assert xg.notna().all()


def test_first_season_falls_back_to_itself():
    shots = _shots(2024, 3000, 0.4, 0.04)
    assert xg_model.shot_xg(shots).notna().all()


def test_add_match_xg_sums_by_side_and_leaves_missing_as_nan():
    shots = pd.DataFrame({"espn_id": [1, 1, 1], "side": ["home", "home", "home"], "xg": [0.2, 0.3, 0.1]})
    matches = pd.DataFrame({"espn_id": [1, 2]})
    out = xg_model.add_match_xg(matches, shots).set_index("espn_id")
    assert abs(out.loc[1, "home_xg"] - 0.6) < 1e-9
    assert out.loc[1, "away_xg"] == 0.0  # tuvo relato, pero el visitante no tiró
    assert np.isnan(out.loc[2, "home_xg"])
