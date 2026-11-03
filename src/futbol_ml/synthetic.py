"""Datos sintéticos con la misma forma que la ingesta real, para demos y tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from futbol_ml.ingest import MATCH_COLUMNS, PLAYER_COLUMNS

POSITIONS = ["Goalkeeper", "Defender", "Midfielder", "Attacker"]
ATTACK_WEIGHT = {"Goalkeeper": 0.0, "Defender": 0.15, "Midfielder": 0.5, "Attacker": 1.0}


def synthetic_matches(
    league_id: int, seasons: list[int], n_teams: int = 20, upcoming: int = 10, seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + league_id)
    strength = rng.normal(0, 0.35, n_teams)
    team_ids = np.arange(n_teams) + league_id * 1000
    rows, fixture_id = [], league_id * 1_000_000
    for season in seasons:
        start = pd.Timestamp(f"{season}-02-01", tz="UTC")
        pairs = [(h, a) for h in range(n_teams) for a in range(n_teams) if h != a]
        rng.shuffle(pairs)
        for i, (h, a) in enumerate(pairs):
            fixture_id += 1
            date = start + pd.Timedelta(days=i // (n_teams // 2) * 3)
            is_upcoming = season == seasons[-1] and i >= len(pairs) - upcoming
            if is_upcoming:  # los pendientes van en el futuro, como en los datos reales
                date = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1 + i % 7)
            lam_h = np.exp(0.25 + strength[h] - strength[a])
            lam_a = np.exp(0.0 + strength[a] - strength[h])
            rows.append({
                "fixture_id": fixture_id, "date": date, "league_id": league_id,
                "league_name": f"Liga {league_id}", "season": season, "round": f"Fecha {i // (n_teams // 2) + 1}",
                "status": "NS" if is_upcoming else "FT",
                "home_id": int(team_ids[h]), "home_name": f"Equipo {team_ids[h]}",
                "away_id": int(team_ids[a]), "away_name": f"Equipo {team_ids[a]}",
                "home_goals": None if is_upcoming else int(rng.poisson(lam_h)),
                "away_goals": None if is_upcoming else int(rng.poisson(lam_a)),
            })
        strength = 0.8 * strength + rng.normal(0, 0.1, n_teams)
    return pd.DataFrame(rows, columns=MATCH_COLUMNS)


def synthetic_players(league_id: int, seasons: list[int], n_players: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed + league_id + 7)
    skill = rng.normal(0, 1, n_players)
    positions = rng.choice(POSITIONS, n_players, p=[0.1, 0.35, 0.35, 0.2])
    base_age = rng.integers(18, 33, n_players)
    rows = []
    for offset, season in enumerate(seasons):
        for pid in range(n_players):
            minutes = float(np.clip(rng.normal(1500 + 500 * skill[pid], 700), 0, 3400))
            if minutes < 90:
                continue
            nineties = minutes / 90
            attack = ATTACK_WEIGHT[positions[pid]] * np.exp(0.3 * skill[pid])
            shots = rng.poisson(2.2 * attack * nineties)
            rows.append({
                "player_id": league_id * 10_000 + pid, "name": f"Jugador {pid}", "age": float(base_age[pid] + offset),
                "position": positions[pid], "team_id": pid % 20, "team_name": f"Equipo {pid % 20}",
                "league_id": league_id, "season": season, "appearances": float(round(nineties + 2)),
                "minutes": minutes, "goals": float(rng.poisson(0.35 * attack * nineties)),
                "assists": float(rng.poisson(0.15 * (attack + 0.3) * nineties)),
                "shots_total": float(shots), "shots_on": float(rng.binomial(shots, 0.4)),
                "passes_key": float(rng.poisson(1.0 * (attack + 0.3) * nineties)),
                "passes_total": float(rng.poisson(35 * nineties)),
                "tackles": float(rng.poisson((1.5 - attack) * nineties)) if attack < 1.5 else 0.0,
                "dribbles_success": float(rng.poisson(0.8 * attack * nineties)),
                "rating": float(np.clip(6.7 + 0.25 * skill[pid] + rng.normal(0, 0.15), 5.5, 9)),
            })
        skill = skill + rng.normal(0, 0.15, n_players)
    return pd.DataFrame(rows, columns=PLAYER_COLUMNS)
