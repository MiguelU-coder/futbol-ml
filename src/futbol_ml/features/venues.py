"""Variables de estadio: distancia de viaje, cancha neutral y capacidad.

Si el dataset dice en qué estadio se jugó un partido, se usa ese; si no, el
estadio habitual del local. La "casa" de cada equipo es su estadio habitual
(más fiable que la ciudad del dataset, que tiene algún error).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from futbol_ml.reference import ReferenceData

VENUE_COLUMNS = ["away_travel_km", "home_travel_km", "neutral_venue", "stadium_capacity"]
EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def add_venue_features(features: pd.DataFrame, reference: ReferenceData | None) -> pd.DataFrame:
    """Añade VENUE_COLUMNS. Sin datos de referencia quedan vacías y el modelo las ignora."""
    if reference is None:
        return features.assign(**{col: np.nan for col in VENUE_COLUMNS})

    stadiums = reference.stadiums.set_index("stadium_id")
    home_stadium = reference.team_venues.set_index("team_id")["home_stadium_id"]
    played_at = reference.match_venues.set_index("fixture_id")

    venue = features["fixture_id"].map(played_at["stadium_id"]).fillna(features["home_id"].map(home_stadium))
    neutral = features["fixture_id"].map(played_at["neutral"]).fillna(0)

    def coords(stadium_ids: pd.Series) -> tuple[pd.Series, pd.Series]:
        return stadium_ids.map(stadiums["latitude"]), stadium_ids.map(stadiums["longitude"])

    venue_lat, venue_lon = coords(venue)
    home_lat, home_lon = coords(features["home_id"].map(home_stadium))
    away_lat, away_lon = coords(features["away_id"].map(home_stadium))
    return features.assign(
        away_travel_km=haversine_km(away_lat, away_lon, venue_lat, venue_lon),
        home_travel_km=haversine_km(home_lat, home_lon, venue_lat, venue_lon),
        neutral_venue=neutral.astype(float),
        stadium_capacity=venue.map(stadiums["capacity"]).astype(float),
    )
