"""Lógica de la jornada compartida por el comando `slate` y el notebook.

Selecciona los partidos (top Elo, horizonte en días o un partido concreto), los
predice con el modelo y los cruza con las últimas cuotas guardadas.
"""

from __future__ import annotations

import pandas as pd

from futbol_ml import portfolio, storage
from futbol_ml.features.matches import is_finished
from futbol_ml.features.teams import current_elo
from futbol_ml.markets import market_probabilities
from futbol_ml.models.match_model import MatchModel
from futbol_ml.reference import normalize

RECENT_KICKOFF_GRACE = pd.Timedelta(hours=3)


def upcoming_matches(features: pd.DataFrame, league_id: int | None = None) -> pd.DataFrame:
    """Partidos sin resultado con fecha futura (los aplazados de temporadas pasadas no cuentan)."""
    now = pd.Timestamp.now(tz="UTC") - RECENT_KICKOFF_GRACE
    upcoming = features[~is_finished(features) & (features["date"] >= now)]
    if league_id is not None:
        upcoming = upcoming[upcoming["league_id"] == league_id]
    return upcoming.sort_values("date")


def latest_odds() -> pd.DataFrame:
    """Última cuota prepartido guardada por partido, casa y selección (vacío si no hay)."""
    try:
        odds = storage.load_odds()
    except FileNotFoundError:
        return pd.DataFrame(columns=["fixture_id", "sportsbook", "selection", "odds"])
    odds = odds[odds["fixture_id"].notna() & (odds["captured_at"] < odds["event_start"])]
    latest = odds.sort_values("captured_at").groupby(["fixture_id", "sportsbook", "selection"]).tail(1)
    return latest.assign(fixture_id=latest["fixture_id"].astype(int))


def top_elo(matches: pd.DataFrame, league_id: int, n: int) -> pd.DataFrame:
    """Los `n` equipos con mejor Elo actual: team_id, equipo, elo."""
    league = matches[matches["league_id"] == league_id]
    elo = pd.Series(current_elo(league)).nlargest(n)
    names = pd.concat([
        league[["home_id", "home_name"]].set_axis(["id", "name"], axis=1),
        league[["away_id", "away_name"]].set_axis(["id", "name"], axis=1),
    ]).drop_duplicates("id", keep="last").set_index("id")["name"]
    return pd.DataFrame({"team_id": elo.index, "equipo": names.reindex(elo.index).to_numpy(), "elo": elo.to_numpy()})


def select_matches(
    features: pd.DataFrame, matches: pd.DataFrame, league_id: int, days: int = 7, top: int = 6,
    home: str | None = None, away: str | None = None,
) -> pd.DataFrame:
    """Partidos de la jornada: uno concreto (home/away), los del top Elo o todos (top=0)."""
    upcoming = upcoming_matches(features, league_id)
    upcoming = upcoming[upcoming["date"] <= pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=days)]
    if home or away:
        return upcoming[
            upcoming["home_name"].map(normalize).str.contains(normalize(home or ""), regex=False)
            & upcoming["away_name"].map(normalize).str.contains(normalize(away or ""), regex=False)
        ]
    if top <= 0:
        return upcoming
    best = set(top_elo(matches, league_id, top)["team_id"])
    return upcoming[upcoming["home_id"].isin(best) | upcoming["away_id"].isin(best)]


def build_candidates(
    model: MatchModel, games: pd.DataFrame, odds: pd.DataFrame, cfg: portfolio.PortfolioConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predicciones por partido y una fila por selección con p_modelo, p_mercado y p_final."""
    preds = model.predict(games).join(games[["fixture_id", "date", "home_name", "away_name", "home_elo", "away_elo"]])
    rows = [
        {"fixture_id": int(r.fixture_id), "partido": f"{r.home_name} vs {r.away_name}",
         "home": r.home_name, "away": r.away_name, "selection": sel, "p_modelo": p}
        for r in preds.itertuples()
        for sel, p in market_probabilities(r.xg_home, r.xg_away, r.rho).items()
    ]
    candidates = pd.DataFrame(rows).merge(portfolio.market_consensus(odds), on=["fixture_id", "selection"], how="left")
    candidates["p_final"] = portfolio.blend(candidates["p_modelo"], candidates["p_mercado"], cfg.model_weight)
    return preds, candidates
